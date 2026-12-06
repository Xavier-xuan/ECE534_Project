"""Opt-in eager calibration capture; timed servers never install this wrapper."""
from functools import wraps
import json
import os
from pathlib import Path

import numpy as np
import torch


def configure_cwh_experiment(runners):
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
        self.root = Path(directory)
        self.marker = self.root / "active_split"
        self.rank_dir = self.root / f"rank{self.rank}"
        self.rank_dir.mkdir()
        self.steps = int(os.getenv("MOE_CWH_CAPTURE_STEPS", "5"))
        self.stride = int(os.getenv("MOE_CWH_CAPTURE_STRIDE", "8"))
        if self.steps < 2 or self.stride < 1:
            raise ValueError("CWH capture requires at least two samples and a positive stride")
        self.calls = {}
        self.meta = dict(rank=self.rank, ep_size=self.size, gamma=settings.gamma,
                         min_weight=settings.min_weight, maps={})

    def wrap(self, layer, expert_map, stock):
        if expert_map is None or expert_map.numel() != 128:
            raise ValueError(f"Cannot capture expert placement for layer {layer}")
        self.meta["maps"][layer] = expert_map.detach().cpu().tolist()

        @wraps(stock)
        def captured(hidden_states, logits, indices_type, **kwargs):
            weights, ids = stock(hidden_states, logits, indices_type, **kwargs)
            try:
                split = self.marker.read_text().strip()
            except FileNotFoundError:
                return weights, ids
            if split not in ("train", "holdout"):
                raise ValueError(f"Invalid CWH capture split: {split}")
            key = split, layer
            call = self.calls.get(key, 0)
            if call <= (self.steps - 1) * self.stride:
                self.calls[key] = call + 1
                if call % self.stride == 0:
                    self.record(split, layer, call, logits, weights, ids)
            return weights, ids

        return captured

    def record(self, split, layer, call, logits, weights, ids):
        from vllm.forward_context import get_forward_context
        from vllm.model_executor.layers.fused_moe.router.fused_topk_router import (
            _get_padding_mask,
        )

        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("CWH calibration must use --enforce-eager")
        dp = get_forward_context().dp_metadata
        if dp is None or len(dp.num_tokens_across_dp_cpu) != self.size:
            raise RuntimeError("CWH calibration requires source geometry from the DP forward")
        padding = _get_padding_mask(ids.shape[0])
        valid = (ids >= 0).all(dim=1) if padding is None else ~padding
        rows = torch.cat((logits.float(), ids.float(), weights.float(),
                          valid[:, None].float()), dim=1)
        with (self.rank_dir / f"{split}_{layer:02d}.npyseq").open("ab") as stream:
            np.save(stream, np.array([call, *dp.num_tokens_across_dp_cpu.tolist()]),
                    allow_pickle=False)
            np.save(stream, rows.detach().cpu().numpy(), allow_pickle=False)

    def finish_setup(self):
        (self.rank_dir / "placement.json").write_text(json.dumps(self.meta))
