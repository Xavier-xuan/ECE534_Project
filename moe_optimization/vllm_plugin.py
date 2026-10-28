"""vLLM general plugin (entry point `vllm.general_plugins`) for P2.

Does nothing unless MOE_EP_HOT_SPLIT=<plan.json> (moe_optimization/
hot_split_plan.py) is set. After the model loads, every MoE layer with hot
experts in the plan gets a HotSplit (vllm/.../fused_moe/ep_hot_split.py on the
moe-imbalance branch): this EP rank's 1/P slice of each hot expert, read from
the checkpoint, so the rank can compute that slice for all routed tokens.
"""

import json
import os
from functools import wraps

import torch

_registered = False


def register() -> None:
    global _registered
    plan_path = os.environ.get("MOE_EP_HOT_SPLIT")
    if _registered or not plan_path:
        return
    _registered = True
    with open(plan_path) as f:
        plan = json.load(f)

    from vllm.v1.worker.gpu.model_runner import GPUModelRunner as RunnerV2
    from vllm.v1.worker.gpu_model_runner import GPUModelRunner as RunnerV1

    for cls in (RunnerV1, RunnerV2):
        orig = cls.load_model

        def load_model(self, *args, _orig=orig, **kwargs):
            out = _orig(self, *args, **kwargs)
            _attach_hot_split(self.get_model(), self.model_config.model, plan)
            return out

        cls.load_model = wraps(orig)(load_model)


def _attach_hot_split(model: torch.nn.Module, model_name: str,
                      plan: dict) -> None:
    from vllm.logger import init_logger
    from vllm.model_executor.layers.fused_moe.ep_hot_split import HotSplit
    from vllm.model_executor.layers.fused_moe.experts.triton_moe import (
        TritonExperts)
    from vllm.model_executor.layers.fused_moe.layer import MoERunner
    logger = init_logger("vllm.moe_optimization")

    runners = [m for m in model.modules() if isinstance(m, MoERunner)]
    parallel = runners[0].moe_config.moe_parallel_config
    ep_rank, ep_size = parallel.ep_rank, parallel.ep_size
    assert ep_size == plan["ep_size"], (ep_size, plan["ep_size"])
    reader = _CheckpointReader(model_name)
    seen = set()
    num_hot = 0
    for m in runners:
        hot = plan["hot"].get(str(m.layer_id), [])
        if not hot:
            continue
        experts = m._quant_method.moe_kernel.impl.fused_experts
        assert isinstance(experts, TritonExperts), type(experts)
        assert id(experts) not in seen, "TritonExperts shared across layers"
        seen.add(id(experts))
        w13, w2 = reader.slices(m.layer_id, hot, ep_rank, ep_size,
                                m.expert_map.device)
        experts.hot_split = HotSplit(hot, m.expert_map, w13, w2)
        num_hot += len(hot)
    logger.info("moe_optimization: hot split on %d layers, %d experts, EP "
                "rank %d/%d", len(seen), num_hot, ep_rank, ep_size)


class _CheckpointReader:
    """Reads slices of expert weights straight from the safetensors files."""

    def __init__(self, model_name: str):
        from huggingface_hub import snapshot_download
        self.root = snapshot_download(model_name, local_files_only=True)
        with open(os.path.join(self.root, "model.safetensors.index.json")) as f:
            self.weight_map = json.load(f)["weight_map"]
        self._files = {}

    def _slice(self, name: str):
        from safetensors import safe_open
        path = os.path.join(self.root, self.weight_map[name])
        if path not in self._files:
            self._files[path] = safe_open(path, framework="pt", device="cpu")
        return self._files[path].get_slice(name)

    def slices(self, layer: int, experts: list[int], rank: int, size: int,
               device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        """Slice `rank` of `size` along the intermediate dim of each expert:
        [h, 2 * I / P, K] (gate rows then up rows) and [h, K, I / P]."""
        w13, w2 = [], []
        for e in experts:
            prefix = f"model.layers.{layer}.mlp.experts.{e}."
            gate = self._slice(prefix + "gate_proj.weight")
            inter = gate.get_shape()[0]
            assert inter % size == 0, (inter, size)
            cols = slice(rank * inter // size, (rank + 1) * inter // size)
            up = self._slice(prefix + "up_proj.weight")
            down = self._slice(prefix + "down_proj.weight")
            w13.append(torch.cat([gate[cols], up[cols]]))
            w2.append(down[:, cols])
        return (torch.stack(w13).to(device).contiguous(),
                torch.stack(w2).to(device).contiguous())
