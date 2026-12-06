"""Opt-in eager calibration capture; timed servers never install this wrapper."""
from contextvars import ContextVar
from dataclasses import dataclass, field
from functools import wraps
import json
import os
from pathlib import Path

import numpy as np
import torch


TRACE_VERSION = -2
SPLITS = {"train": 1, "holdout": 2}
SPLIT_NAMES = {code: name for name, code in SPLITS.items()}


@dataclass(frozen=True)
class Sample:
    split: int
    step: int
    real: tuple[bool, ...]
    geometry: tuple[int, ...]


@dataclass
class ForwardCapture:
    dummy: bool
    sample: Sample | None = None
    layers: set[int] = field(default_factory=set)


def configure_cwh_experiment(model_runner, runners):
    """Called only by the CWH launcher, before the original router installer."""
    from routing_control.combined import Settings

    settings = Settings()
    if directory := os.environ.get("MOE_CWH_CAPTURE_DIR"):
        if settings.policies is not None:
            raise ValueError("CWH capture requires CWH to be disabled")
        capture = Capture(directory, settings)
        for runner in runners:
            router = runner.router
            router._compute_routing = capture.wrap(runner.layer_id, runner.expert_map,
                                                   router._compute_routing)
        capture.finish_setup()
        capture.install(model_runner)
    elif settings.policies is not None:
        validate_treatment(runners, settings)


def validate_treatment(runners, settings):
    from vllm.distributed.parallel_state import get_ep_group

    policy = settings.policies[0]
    calibration = policy.get("calibrated_ged")
    if calibration != (settings.gamma, settings.min_weight):
        raise ValueError("CWH policy was calibrated with different routing settings")
    target_ep = policy.get("target_ep_size")
    ep = get_ep_group()
    if ep.world_size != target_ep:
        raise ValueError(f"CWH policy targets EP{target_ep}, found EP{ep.world_size}")
    slots = 128 // target_ep
    expected = [i % slots if i // slots == ep.rank_in_group else -1 for i in range(128)]
    if any(runner.expert_map is None or runner.expert_map.cpu().tolist() != expected
           for runner in runners):
        raise ValueError("CWH policy requires the calibrated linear expert placement")


class Capture:
    def __init__(self, directory, settings):
        from vllm.distributed.parallel_state import get_dp_group, get_ep_group

        ep, dp = get_ep_group(), get_dp_group()
        self.rank, self.size = ep.rank_in_group, ep.world_size
        if (self.size not in (4, 8, 16) or dp.world_size != self.size
                or dp.rank_in_group != self.rank):
            raise ValueError("CWH calibration requires TP1 and matching DP/linear EP ranks")
        self.dp = dp
        self.root = Path(directory)
        self.marker = self.root / "active_split"
        self.rank_dir = self.root / f"rank{self.rank}"
        self.rank_dir.mkdir()
        self.steps = int(os.getenv("MOE_CWH_CAPTURE_STEPS", "5"))
        self.stride = int(os.getenv("MOE_CWH_CAPTURE_STRIDE", "8"))
        if self.steps < 2 or self.stride < 1:
            raise ValueError("CWH capture requires at least two samples and a positive stride")
        self.forward = ContextVar("cwh_capture_forward", default=None)
        self.next_step = 0
        self.split_steps = {code: 0 for code in SPLIT_NAMES}
        self.meta = dict(rank=self.rank, ep_size=self.size, gamma=settings.gamma,
                         min_weight=settings.min_weight, capture_steps=self.steps,
                         capture_stride=self.stride, maps={})

    def install(self, model_runner):
        from vllm.v1.worker import dp_utils
        from vllm.v1.worker.gpu import dp_utils as gpu_dp_utils

        # vLLM 0.32.0 calls _run_ar only on the coordinating V1 path. V2
        # calls sync_cudagraph_and_dp_padding and checks its skip context inside.
        native_v1 = dp_utils._run_ar
        native_v2 = gpu_dp_utils.sync_cudagraph_and_dp_padding

        @wraps(native_v1)
        def sync_v1(should_ubatch, orig_num_tokens_per_ubatch,
                    padded_num_tokens_per_ubatch, cudagraph_mode, parallel_config):
            result = native_v1(should_ubatch, orig_num_tokens_per_ubatch,
                               padded_num_tokens_per_ubatch, cudagraph_mode, parallel_config)
            self.synchronize(padded_num_tokens_per_ubatch)
            return result

        @wraps(native_v2)
        def sync_v2(cudagraph_manager, desired_batch_desc, num_tokens, *args, **kwargs):
            result = native_v2(cudagraph_manager, desired_batch_desc, num_tokens, *args, **kwargs)
            if not dp_utils.should_skip_dp_coordination():
                self.synchronize(num_tokens)
            return result

        dp_utils._run_ar = sync_v1
        gpu_dp_utils.sync_cudagraph_and_dp_padding = sync_v2
        model_runner.execute_model = self.wrap_forward(model_runner.execute_model)
        model_runner._dummy_run = self.wrap_forward(model_runner._dummy_run, dummy=True)

    def wrap_forward(self, run, dummy=False):
        @wraps(run)
        def forward(*args, **kwargs):
            parent = self.forward.get()
            state = ForwardCapture(dummy or bool(kwargs.get("dummy_run"))
                                   or bool(parent and parent.dummy))
            token = self.forward.set(state)
            try:
                result = run(*args, **kwargs)
                if state.sample is not None and state.layers != self.meta["maps"].keys():
                    raise RuntimeError(f"Incomplete CWH capture on rank {self.rank}, "
                                       f"step {state.sample.step}: missing MoE layers")
                return result
            finally:
                self.forward.reset(token)

        return forward

    def synchronize(self, local_tokens):
        """Run on every rank immediately after vLLM's native DP batch collective."""
        state = self.forward.get()
        control = torch.zeros(2 + 2 * self.size, dtype=torch.int64, device="cpu")
        if self.rank == 0:
            try:
                phase = SPLITS.get(self.marker.read_text().strip(), -1)
            except FileNotFoundError:
                phase = 0
            except (OSError, UnicodeError):
                phase = -1
            control[0] = self.next_step
            control[1] = phase
            self.next_step += 1
        # Dummy ranks still run the model and may have a nonzero native token count.
        control[2 + self.rank] = int(state is not None and not state.dummy and local_tokens > 0)
        control[2 + self.size + self.rank] = local_tokens
        torch.distributed.all_reduce(control, group=self.dp.cpu_group)
        step, split, *rank_data = control.tolist()
        real = tuple(map(bool, rank_data[:self.size]))
        if split < 0:
            raise ValueError("Invalid or unreadable active_split on CWH DP rank 0")
        if state is not None and state.sample is not None:
            raise RuntimeError(f"Multiple DP steps in one sampled CWH forward on rank {self.rank}")
        if split == 0 or not any(real):
            return
        ordinal = self.split_steps[split]
        if ordinal > (self.steps - 1) * self.stride:
            return
        self.split_steps[split] = ordinal + 1
        if ordinal % self.stride == 0:
            if state is None:
                raise RuntimeError(f"CWH DP step {step} has no unique model forward on rank {self.rank}")
            state.sample = Sample(split, step, real, tuple(rank_data[self.size:]))

    def wrap(self, layer, expert_map, stock):
        if expert_map is None or expert_map.numel() != 128:
            raise ValueError(f"Cannot capture expert placement for layer {layer}")
        self.meta["maps"][layer] = expert_map.detach().cpu().tolist()

        @wraps(stock)
        def captured(hidden_states, logits, indices_type, **kwargs):
            weights, ids = stock(hidden_states, logits, indices_type, **kwargs)
            state = self.forward.get()
            if state is not None and state.sample is not None:
                if layer in state.layers:
                    raise RuntimeError(f"Duplicate CWH capture of layer {layer}, step {state.sample.step}")
                self.record(state.sample, layer, logits, weights, ids)
                state.layers.add(layer)
            return weights, ids

        return captured

    def record(self, sample, layer, logits, weights, ids):
        from vllm.forward_context import get_forward_context
        from vllm.model_executor.layers.fused_moe.router.fused_topk_router import (
            _get_padding_mask,
        )

        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("CWH calibration must use --enforce-eager")
        dp = get_forward_context().dp_metadata
        if dp is None or len(dp.num_tokens_across_dp_cpu) != self.size:
            raise RuntimeError("CWH calibration requires source geometry from the DP forward")
        geometry = tuple(dp.num_tokens_across_dp_cpu.tolist())
        if geometry != sample.geometry or ids.shape[0] != geometry[self.rank]:
            raise RuntimeError(f"CWH forward geometry disagrees with DP step {sample.step} "
                               f"on rank {self.rank}")
        if sample.real[self.rank]:
            padding = _get_padding_mask(ids.shape[0])
            valid = (ids >= 0).all(dim=1) if padding is None else ~padding
        else:
            valid = torch.zeros(ids.shape[0], dtype=torch.bool, device=ids.device)
        rows = torch.cat((logits.float(), ids.float(), weights.float(),
                          valid[:, None].float()), dim=1)
        with (self.rank_dir / f"{SPLIT_NAMES[sample.split]}_{layer:02d}.npyseq").open("ab") as stream:
            np.save(stream, np.array([TRACE_VERSION, sample.split, sample.step, *geometry]),
                    allow_pickle=False)
            np.save(stream, rows.detach().cpu().numpy(), allow_pickle=False)

    def finish_setup(self):
        (self.rank_dir / "placement.json").write_text(json.dumps(self.meta))
