"""CWH and GED as one vLLM 0.32 router, under DP-attention + EP (any EP size).

Both are off unless their environment variable is set; with both off the
stock router runs untouched. They replace only the routing decision, so the
expert computation stays in vLLM's fused_moe (with or without the rewritten
MOE_EP_* kernels).

  MOE_CWH_POLICY=<json>   Cold-to-Warm + Hot replication (cold_to_warm/).
      Per enabled layer (C, W, H): the checkpoint's H weights are also loaded
      into C's slot and C's own weights are dropped; routes to C go to W, and
      a hashed replica_fraction of the routes to H go to the copy in slot C.
      MOE_CWH_FRACTION overrides every layer's replica_fraction.
  MOE_GED_GAMMA=<float>   Global Expanded Drop with original top-4 priority
      (capacity_aware/, policy top4_ed). Every physical expert slot takes at
      most cap = min(n, floor(gamma * n * 8 / 128)) of a source's n tokens.
      Candidates: the token's original top-4 (by rank, then probability), then
      the tokens that nominated the slot (each token nominates its best slot
      in each of the four 32-slot groups; one winner per window of the n
      rows) if the nomination weight reaches MOE_GED_MIN_WEIGHT (0.0625).
      With cap == 0 the stock top-8 is kept, as in the original.

Differences from the originals, all forced by the serving setup:
  * GED's source is the DP rank's own tokens. The original replicated the
    batch over TP4 and split it into four virtual sources; its capacity and
    nominations were already computed per source, so a DP rank (which sees
    exactly one source) needs no communication. The nomination groups stay
    the original EP4 shards (4 x 32 experts) at every EP size, which keeps the
    routing (and the quality) independent of the GPU count and bounds a token
    to 4 + 4 = 8 routes, so the [tokens, 8] layout of fused_moe is kept; a
    dropped route is id -1 with weight 0, as vLLM's padding rows.
  * Combined, GED runs on the physical slots after the CWH mapping: slot C
    holds H's copy for the hashed rows (with H's probability), slot W also
    takes C's routes, and each physical slot gets the same capacity. A token
    whose top-8 has both C and W keeps one W route with both weights.
  * CWH's hash salt uses a fixed call number, so it is CUDA-graph safe; the
    original advanced it on every eager call.
  * Capacity and windows count only real rows (CUDA-graph padding excluded).
"""

import importlib.util
import math
import os
from functools import partial
from pathlib import Path

import torch

PROJ = Path(__file__).resolve().parent.parent
TOP_K = 8
NUM_EXPERTS = 128
GROUP = 32          # nomination group: the original EP4 shard
TOP_PRIORITY = 4    # original top-4 priority


def _load_cwh_policy_module():
    spec = importlib.util.spec_from_file_location(
        "cwh_policy", PROJ / "cold_to_warm" / "cwh_v4" / "policy.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ------------------------------------------------------------------ settings

class Settings:
    def __init__(self):
        self.cwh_path = os.environ.get("MOE_CWH_POLICY") or None
        g = os.environ.get("MOE_GED_GAMMA")
        self.gamma = float(g) if g else None
        self.min_weight = float(os.environ.get("MOE_GED_MIN_WEIGHT", "0.0625"))
        frac = os.environ.get("MOE_CWH_FRACTION")
        self.cwh_fraction = float(frac) if frac else None
        if self.gamma is not None and not (math.isfinite(self.gamma) and self.gamma > 0):
            raise ValueError("MOE_GED_GAMMA must be positive")
        if not 0 <= self.min_weight <= 1:
            raise ValueError("MOE_GED_MIN_WEIGHT must be in [0, 1]")
        self.policies = None
        if self.cwh_path:
            pol = _load_cwh_policy_module()
            self.policies = pol.read_policy(self.cwh_path)
            self.salt_for = pol.salt_for

    @property
    def enabled(self):
        return self.cwh_path is not None or self.gamma is not None

    def cwh_layer(self, layer_id):
        """(cold, warm, hot, threshold, salt) or None for a native layer."""
        if self.policies is None:
            return None
        cfg = self.policies[layer_id]
        if not cfg["enabled"]:
            return None
        p = cfg["replica_fraction"] if self.cwh_fraction is None else self.cwh_fraction
        return (cfg["cold"], cfg["warm"], cfg["hot"], int(p * (1 << 24)),
                self.salt_for(layer_id, 1))


# ------------------------------------------------------------------ CWH

def _hash24(rows: torch.Tensor, salt: int) -> torch.Tensor:
    """policy.hash24 in int64 arithmetic (uint32 wrap-around by masking)."""
    m = 0xFFFFFFFF
    x = (rows + salt) & m
    x = ((x ^ (x >> 16)) * 0x7FEB352D) & m
    x = ((x ^ (x >> 15)) * 0x846CA68B) & m
    return (x ^ (x >> 16)) & 0xFFFFFF


def cwh_moved_rows(num_rows: int, cwh, device) -> torch.Tensor:
    _, _, _, threshold, salt = cwh
    rows = torch.arange(num_rows, device=device, dtype=torch.int64)
    return _hash24(rows, salt) < threshold


def cwh_map_ids(ids: torch.Tensor, cwh) -> torch.Tensor:
    """Logical top-k ids -> physical slots (C -> W, hashed H -> C)."""
    c, w, h, _, _ = cwh
    moved = cwh_moved_rows(ids.shape[0], cwh, ids.device)[:, None]
    out = torch.where(ids == c, w, ids)
    return torch.where((ids == h) & moved, c, out)


def cwh_map_probs(probs: torch.Tensor, cwh) -> torch.Tensor:
    """Per-slot probabilities after the mapping (used by GED only)."""
    c, w, h, _, _ = cwh
    moved = cwh_moved_rows(probs.shape[0], cwh, probs.device)
    out = probs.clone()
    out[:, w] = probs[:, w] + probs[:, c]
    out[:, c] = torch.where(moved, probs[:, h], 0.0)
    out[:, h] = torch.where(moved, 0.0, probs[:, h])
    return out


# ------------------------------------------------------------------ GED

def ged_capacity(n, gamma):
    """The original _geometry for one source (n rows); n may be a tensor."""
    if isinstance(n, torch.Tensor):
        c = torch.floor(gamma * n.double() * 8 / 128).long()
        return torch.minimum(c, n.long())
    return min(n, math.floor(gamma * n * 8 / 128))


def ged_route(logits, weights, ids, *, gamma, min_weight, cwh=None, valid_rows=None):
    """GED top4_ed for one source.

    logits [n, 128]; (weights, ids) the stock renormalized top-8. valid_rows:
    bool [n] (False for CUDA-graph padding rows), or None. Returns
    (weights [n, 8] fp32, ids [n, 8] int64 physical slots, -1 = no route).
    """
    n, E = logits.shape
    dev = logits.device
    assert E == NUM_EXPERTS and ids.shape == (n, TOP_K)
    cap_static = ged_capacity(n, gamma)
    if cap_static == 0:  # also every real-row capacity is 0: stock top-8
        out = cwh_map_ids(ids.long(), cwh) if cwh is not None else ids.long()
        if valid_rows is not None:
            out = torch.where(valid_rows[:, None], out, -1)
        return weights.float(), out

    probs = logits.float().softmax(dim=-1)
    # Original ranks by gate logit, ties kept in the supplied order (as GED).
    perm = logits.gather(1, ids.long()).argsort(dim=1, descending=True, stable=True)
    ids = ids.long().gather(1, perm)
    ws = weights.float().gather(1, perm)
    denom = probs.gather(1, ids).sum(dim=1)            # top-8 probability mass
    if cwh is not None:
        ids = cwh_map_ids(ids, cwh)
        probs = cwh_map_probs(probs, cwh)

    rows = torch.arange(n, device=dev)
    if valid_rows is None:
        valid_rows = torch.ones(n, dtype=torch.bool, device=dev)
        n_real = torch.full((), n, dtype=torch.int64, device=dev)
    else:
        n_real = valid_rows.sum()
    cap = ged_capacity(n_real, gamma)                  # tensor scalar

    # Top-4 priority 5 - rank (best rank wins); weights summed per slot.
    top = ids[:, :TOP_PRIORITY]
    prio = torch.zeros(n, E, dtype=torch.int64, device=dev)
    prio.scatter_reduce_(1, top, (5 - torch.arange(TOP_PRIORITY, device=dev)).expand(n, -1),
                         reduce="amax")
    top_w = torch.zeros(n, E, dtype=torch.float32, device=dev)
    top_w.scatter_add_(1, top, ws[:, :TOP_PRIORITY])

    # Nominations: best slot of each 32-slot group (ties -> lower slot).
    grouped = probs.view(n, E // GROUP, GROUP)
    best = grouped.argmax(dim=2) + torch.arange(0, E, GROUP, device=dev)
    nominated = torch.zeros(n, E, dtype=torch.bool, device=dev)
    nominated.scatter_(1, best, True)
    # One winner per (window, slot): highest probability, then lowest row.
    pbits = probs.view(torch.int32).long()             # >= 0: order = value
    row_key = 0xFFFFFF - rows
    nom_key = torch.where(nominated & valid_rows[:, None],
                          (pbits << 24) | row_key[:, None], 0)
    window = torch.div((rows + 1) * cap - 1, n_real.clamp(min=1), rounding_mode="floor")
    window = window.clamp(0, cap_static - 1)
    win_max = torch.zeros(cap_static, E, dtype=torch.int64, device=dev)
    win_max.scatter_reduce_(0, window[:, None].expand(n, E), nom_key, reduce="amax")
    nom_w = probs / denom[:, None]
    chosen = (nom_key > 0) & (nom_key == win_max.gather(0, window[:, None].expand(n, E))) \
        & (nom_w >= min_weight)

    # Keep the best `cap` candidates of each slot.
    priority = torch.where(prio > 0, prio, chosen.long())
    priority = torch.where(valid_rows[:, None], priority, 0)
    key = torch.where(priority > 0, (priority << 56) | (pbits << 24) | row_key[:, None], 0)
    best_keys, best_rows = key.topk(cap_static, dim=0)          # [cap_static, E]
    keep_slot = (best_keys > 0) & (torch.arange(cap_static, device=dev)[:, None] < cap)
    kept = torch.zeros(n, E, dtype=torch.bool, device=dev)
    kept.scatter_(0, best_rows, keep_slot)   # rows are distinct per column
    route_w = torch.where(prio > 0, top_w, nom_w)

    # Back to [n, 8]: at most 4 top-4 + 4 nominations per token.
    score = torch.where(kept, route_w, -1.0)
    out_w, out_ids = score.topk(TOP_K, dim=1)
    live = out_w >= 0
    out_ids = torch.where(live, out_ids, -1)
    out_w = torch.where(live, out_w, 0.0)

    # cap == 0 for the real rows (tiny steps): stock top-8, as the original.
    stock_ids = torch.where(valid_rows[:, None], ids, -1)
    use_stock = cap == 0
    out_ids = torch.where(use_stock, stock_ids, out_ids)
    out_w = torch.where(use_stock, ws, out_w)
    return out_w, out_ids


# ------------------------------------------------------------------ vLLM hooks

def routing_fn(settings: Settings, layer_id: int):
    """Replacement for one FusedTopKRouter's _compute_routing, or None."""
    cwh = settings.cwh_layer(layer_id)
    if cwh is None and settings.gamma is None:
        return None

    def compute(router, orig, hidden_states, router_logits, indices_type, *,
                input_ids=None):
        from routing_control.ged_triton import (MAX_ROWS, cwh_map_triton,
                                                ged_route_triton)
        weights, ids = orig(hidden_states, router_logits, indices_type,
                            input_ids=input_ids)
        if settings.gamma is None:
            return weights, cwh_map_triton(ids, cwh)
        from vllm.model_executor.layers.fused_moe.router.fused_topk_router import (
            _get_padding_mask)
        pad = _get_padding_mask(ids.shape[0])
        valid = None if pad is None else ~pad
        route = ged_route_triton if ids.shape[0] <= MAX_ROWS else ged_route
        w, new_ids = route(router_logits, weights, ids, gamma=settings.gamma,
                           min_weight=settings.min_weight, cwh=cwh, valid_rows=valid)
        return w, new_ids.to(ids.dtype)

    return compute


def install(model, logger) -> None:
    """Called after load_model: wrap the router of every MoE layer."""
    settings = Settings()
    if not settings.enabled:
        return
    from vllm.model_executor.layers.fused_moe.layer import MoERunner
    from vllm.model_executor.layers.fused_moe.router.fused_topk_router import (
        FusedTopKRouter)
    runners = [m for m in model.modules() if isinstance(m, MoERunner)]
    wrapped = 0
    for m in runners:
        r = m.router
        if type(r) is not FusedTopKRouter or r.top_k != TOP_K or not r.renormalize \
                or r.global_num_experts != NUM_EXPERTS or r.eplb_state is not None:
            raise RuntimeError(f"combined routing expects Qwen3-30B-A3B's stock top-8 "
                               f"router without EPLB, got {type(r).__name__}")
        fn = routing_fn(settings, m.layer_id)
        if fn is None:
            continue
        r._compute_routing = partial(fn, r, r._compute_routing)
        wrapped += 1
    logger.info("combined routing: CWH=%s GED gamma=%s min_weight=%s; %d/%d MoE "
                "layers rerouted", settings.cwh_path, settings.gamma,
                settings.min_weight, wrapped, len(runners))


def patch_weight_loading() -> None:
    """CWH: load H's checkpoint tensors into C's slot as well (before load)."""
    settings = Settings()
    if settings.policies is None:
        return
    from collections import Counter

    from vllm.model_executor.models.qwen3_moe import Qwen3MoeForCausalLM
    pol = _load_cwh_policy_module()
    orig = Qwen3MoeForCausalLM.load_weights

    def load_weights(self, weights):
        audit = Counter()
        out = orig(self, pol.remap_weights(weights, settings.policies, audit))
        pol.validate_audit(audit, settings.policies)
        return out

    Qwen3MoeForCausalLM.load_weights = load_weights
