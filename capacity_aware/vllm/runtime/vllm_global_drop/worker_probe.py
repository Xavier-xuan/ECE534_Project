"""Untimed vLLM worker replay. Only named RPC methods cross the worker boundary."""
from collections import defaultdict
from functools import wraps

import torch
from .readout import capture_stats, reset_capture_stats


def terminal_differences(logits, ids, weights, valid, terminal, first, topk_fn=None):
    """Check every local expert ID, multiplicity and mixing weight at actual sampled rows."""
    if terminal is None or terminal.numel() == 0:
        return None
    if topk_fn is None:
        from vllm.model_executor.layers.fused_moe.fused_moe import fused_topk as topk_fn
    selected_logits = logits.index_select(0, terminal)
    expected_w, expected_ids, _ = topk_fn(selected_logits, selected_logits, 8, True)
    all_weights = torch.zeros_like(selected_logits, dtype=torch.float32)
    all_weights.scatter_(1, expected_ids.long(), expected_w)
    expected = torch.zeros_like(selected_logits, dtype=torch.bool).scatter_(1, expected_ids.long(), True)
    local, n = valid.size(0), len(logits)
    kept = torch.zeros((local, n), device=valid.device, dtype=torch.int32)
    actual = torch.zeros_like(kept, dtype=torch.float32)
    safe = ids.clamp(0,n-1).long()
    kept.scatter_add_(1, safe, valid.int())
    actual.scatter_add_(1, safe, torch.where(valid, weights.float(), 0.))
    expected = expected[:, first:first+local].T
    expected_w = all_weights[:, first:first+local].T
    bad_ids = (kept[:,terminal] != expected.int()).sum()
    bad_weights = (~torch.isclose(actual[:,terminal], expected_w, atol=2e-6, rtol=1e-5)).sum()
    return torch.stack((expected.sum(), bad_ids, bad_weights))


def _route_counts(logits, ids, valid, first_expert, world_size):
    # Use the original normalized gate before capacity filtering. Treat all
    # ties at position eight as eligible to give a conservative expansion count.
    probs = torch.softmax(logits, dim=-1, dtype=torch.float32)
    eighth = probs.topk(8, dim=-1).values[:, -1]
    tokens = ids.clamp(0, logits.size(0) - 1).long()
    experts = torch.arange(first_expert, first_expert + ids.size(0), device=ids.device)
    outside = valid & (probs[tokens, experts[:, None]] < eighth[tokens])
    owner = first_expert // ids.size(0)
    size, extra = divmod(logits.size(0), world_size)
    start = owner * size + min(owner, extra)
    stop = start + size + (owner < extra)
    remote = (tokens < start) | (tokens >= stop)
    counts = valid.sum(1, dtype=torch.int64)
    return torch.stack((counts.sum(), ((counts + 31) // 32).sum(),
                        outside.sum(), (outside & remote).sum()))


def capacity_excess(ids, valid, terminal, n, world, gamma):
    """Count only source/expert pairs above quota and check protection explains every extra call."""
    term = torch.zeros(n,device=ids.device,dtype=torch.bool)
    if terminal is not None:
        term[terminal] = True
    forced = term[ids.clamp(0,n-1).long()] & valid
    base, remainder = divmod(n,world)
    start = 0
    excess = valid.new_zeros((),dtype=torch.long)
    violations = excess.clone()
    for src in range(world):
        count = base + (src < remainder)
        cap = int(gamma*count*8/128)
        here = (ids >= start) & (ids < start+count)
        used = (valid & here).sum(1)
        reserved = (forced & here).sum(1)
        excess += (used-cap).clamp_min(0).sum()
        violations += (used-reserved.clamp_min(cap)).clamp_min(0).sum()
        start += count
    return torch.stack((excess,violations))


class ReplayProbe:
    def qwen_ed_begin_replay(self):
        from . import model

        if getattr(self, "_qwen_ed_restore", None):
            raise RuntimeError("Probe already enabled")
        self._qwen_ed_restore = {}
        self._qwen_ed_events = defaultdict(list)
        self._qwen_ed_routes = []
        self._qwen_ed_current_gate = None
        self._qwen_ed_token_layers = 0
        self._qwen_ed_slots = 0
        self._terminal_checks = []
        self._quota_checks = []
        self._terminal_native_layers = 0
        self._terminal_custom_layers = 0
        reset_capture_stats()

        def instrument(fn, stage):
            @wraps(fn)
            def wrapper(*args, **kwargs):
                a = torch.cuda.Event(enable_timing=True)
                b = torch.cuda.Event(enable_timing=True)
                a.record()
                result = fn(*args, **kwargs)
                b.record()
                self._qwen_ed_events[stage].append((a, b))
                if stage == "route":
                    logits = args[0] if args else kwargs["logits"]
                    self._qwen_ed_current_gate = (logits, kwargs["first_expert"], kwargs["world_size"],
                                                  kwargs.get("terminal_indices"),
                                                  kwargs["gamma"] if "prefer_top4" in kwargs else None)
                elif stage == "experts":
                    hidden = args[0] if args else kwargs["hidden"]
                    ids = args[3] if len(args) > 3 else kwargs["ids"]
                    valid = args[5] if len(args) > 5 else kwargs["valid"]
                    logits, first_expert, world_size, terminal, gamma = self._qwen_ed_current_gate
                    self._qwen_ed_current_gate = None
                    # Count after the reduction to avoid injecting topk work
                    # between the expert phase and that layer's collective.
                    self._qwen_ed_pending = (logits, ids, valid, first_expert, world_size, terminal, args[4], gamma)
                    self._qwen_ed_token_layers += hidden.shape[0]
                    self._qwen_ed_slots += valid.numel()
                elif stage == "reduce":
                    logits, ids, valid, first, world, terminal, weights, gamma = self._qwen_ed_pending
                    self._qwen_ed_routes.append(_route_counts(logits, ids, valid, first, world))
                    if gamma is not None:
                        self._quota_checks.append(capacity_excess(ids,valid,terminal,len(logits),world,gamma))
                    check = terminal_differences(logits, ids, weights, valid, terminal, first)
                    if check is not None:
                        self._terminal_checks.append(check)
                        self._terminal_custom_layers += terminal.numel()
                    self._qwen_ed_pending = None
                elif stage == "native_fallback" and args[2] is not None:
                    self._terminal_native_layers += args[2].numel()
                return result
            return wrapper

        functions = {"route": ("plan_routes", "route_fast", "route_rank", "quality_routes"),
                     "native_fallback": ("native_fallback",), "tile_budget": ("apply_tile_budget",),
                     "experts": ("local_moe", "local_moe_fast"),
                     "reduce": ("tensor_model_parallel_all_reduce",)}
        for stage, names in functions.items():
            for name in names:
                original = getattr(model, name, None)
                if original is not None:
                    self._qwen_ed_restore[name] = original
                    setattr(model, name, instrument(original, stage))
        return True

    def qwen_ed_end_replay(self):
        from . import model

        if not getattr(self, "_qwen_ed_restore", None):
            raise RuntimeError("Replay was not armed")
        for name, original in self._qwen_ed_restore.items():
            setattr(model, name, original)
        self._qwen_ed_restore.clear()
        torch.cuda.synchronize()
        counts = {k: len(v) for k, v in self._qwen_ed_events.items()}
        if not counts.get("route") or counts["route"] != counts.get("experts") or counts["route"] != counts.get("reduce"):
            raise RuntimeError(f"Expected a route/expert/reduce sample for each active MoE layer: {counts}")
        admitted, tiles, outside, remote_outside = torch.stack(self._qwen_ed_routes).sum(0).tolist()
        summary = dict(rank=torch.distributed.get_rank(), calls=counts["route"],
                       token_layers=int(self._qwen_ed_token_layers), slots=int(self._qwen_ed_slots),
                       admitted=int(admitted), occupied_tiles32=int(tiles),
                       outside_top8=int(outside), remote_outside_top8=int(remote_outside),
                       stage_ms={k: sum(a.elapsed_time(b) for a,b in v)
                                 for k,v in self._qwen_ed_events.items()})
        checks = torch.stack(self._terminal_checks).sum(0).tolist() if self._terminal_checks else [0,0,0]
        quota = torch.stack(self._quota_checks).sum(0).tolist() if self._quota_checks else [0,0]
        if quota[1]:
            raise RuntimeError(f"{quota[1]} over-capacity calls are unexplained by mandatory readouts")
        summary["mandatory_over_capacity"] = quota[0]
        summary["prompt_final"] = dict(**capture_stats(), custom_token_layers=self._terminal_custom_layers,
                                       native_token_layers=self._terminal_native_layers, expected_local_calls=checks[0],
                                       wrong_expert_counts=checks[1], wrong_weights=checks[2])
        self._qwen_ed_events.clear()
        self._qwen_ed_routes.clear()
        return summary
