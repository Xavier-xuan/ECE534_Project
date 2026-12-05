"""Model adapter for replicated-token TP4/EP4 prefill on one node."""
import json
import math
import os
from pathlib import Path
from types import MethodType

import torch
from vllm.config import VllmConfig
from vllm.distributed import tensor_model_parallel_all_reduce
from vllm.model_executor.layers.fused_moe.fused_moe import fused_topk
from vllm.model_executor.models.qwen3_moe import (
    Qwen3MoeForCausalLM,
    Qwen3MoeSparseMoeBlock,
)

from .experts import local_moe
from .routing import plan_routes
from .fast_route import route_fast
from .rank_route import route_rank
from .tile_budget import apply_tile_budget
from .fast_experts import local_moe_fast
from .protected_route import route_protected
from .readout import install_readout_capture, prompt_final_rows


QUALITY_POLICIES = {"final_ed", "top4_ed", "top4_final_ed"}
READOUT_POLICIES = {"final_ed", "top4_final_ed"}
FAST_EXECUTOR_POLICIES = {"fast_local_ed", "fast_exec_ed", "fast_ed", "tile_ed", "tile_anchor_ed",
                          "rank_ed", "rank_local_ed"} | QUALITY_POLICIES
FAST_ROUTER_POLICIES = {"fast_route_ed", "fast_ed", "tile_ed", "tile_anchor_ed", "rank_ed", "rank_local_ed"}


def quality_routes(logits, *, hidden, prefer_top4, terminal_indices, **options):
    weights, ids, _ = fused_topk(hidden, logits, 8, True)
    return route_protected(logits, prefer_top4=prefer_top4, terminal_indices=terminal_indices,
                           original_top8=(weights, ids), **options)


def native_fallback(block, hidden_states, terminal_indices):
    return Qwen3MoeSparseMoeBlock.forward(block, hidden_states)


def _capacity_forward(block, hidden_states):
    x = hidden_states.reshape(-1, hidden_states.size(-1))
    policy, gamma, groups, min_weight, layer_id, total_layers = block._ed_settings
    # Short decode steps can give every logical source zero expert capacity.
    # Preserve Qwen's native computation on those steps.
    if x.size(0) == 0:
        return hidden_states
    terminal = prompt_final_rows(len(x), x.device) if policy in READOUT_POLICIES else None
    largest_source = (x.size(0) + block.ep_size - 1) // block.ep_size
    if gamma * largest_source * block.experts.top_k < block.n_routed_experts:
        return native_fallback(block, hidden_states, terminal)
    logits, _ = block.gate(x)
    options = dict(first_expert=block.physical_expert_start, local_experts=block.n_local_physical_experts,
                   world_size=block.ep_size, gamma=gamma, min_weight=min_weight, layer_id=layer_id)
    if policy in QUALITY_POLICIES:
        ids, weights, valid = quality_routes(logits, hidden=x, prefer_top4=policy != "final_ed",
                                             terminal_indices=terminal, **options)
    elif policy in FAST_ROUTER_POLICIES:
        if policy in {"rank_ed", "rank_local_ed"}:
            ids, weights, valid = route_rank(logits, local_only=policy == "rank_local_ed", **options)
        else:
            ids, weights, valid = route_fast(logits, **options)
        if policy in {"tile_ed", "tile_anchor_ed"}:
            ids, weights, valid = apply_tile_budget(ids, weights, valid, x.size(0),
                                                   anchor_only=policy == "tile_anchor_ed")
    else:
        method = {"fast_exec_ed": "striped_ed", "fast_local_ed": "local_ed"}.get(policy, policy)
        ids, weights, valid = plan_routes(logits, method=method, k=block.experts.top_k,
                                          groups=groups, **options)
    executor = local_moe_fast if policy in FAST_EXECUTOR_POLICIES else local_moe
    partial = executor(x, block.experts.w13_weight, block.experts.w2_weight, ids, weights, valid)
    combined = tensor_model_parallel_all_reduce(partial) if x.size(0) else partial
    if block._ed_audit and ids.size(1):
        # Once, in profile/warmup. Synchronize here so the marker confirms the
        # kernel and collective completed, not merely that the model loaded.
        live = int(valid.sum().item())
        torch.cuda.synchronize(x.device)
        audit_dir = Path(block._ed_audit)
        audit_dir.mkdir(parents=True, exist_ok=True)
        path = audit_dir / f"rank-{block.ep_rank}.json"
        temporary = path.with_name(f"{path.name}.{os.getpid()}.tmp")
        record = dict(rank=block.ep_rank, policy=policy, gamma=gamma, groups=groups,
                      min_weight=min_weight,
                      layer=layer_id, total_layers=total_layers, num_tokens=x.size(0),
                      first_expert=block.physical_expert_start, local_experts=ids.size(0),
                      slots_per_expert=ids.size(1), valid_local_routes=live,
                      backend="v2_fast_experts" if policy in FAST_EXECUTOR_POLICIES else "vllm_batched_triton",
                      pid=os.getpid())
        temporary.write_text(json.dumps(record) + "\n", encoding="utf-8")
        temporary.replace(path)
        block._ed_audit = None
    return combined.reshape_as(hidden_states)


class CapacityQwen3MoeForCausalLM(Qwen3MoeForCausalLM):
    """Reuse vLLM loading, attention, scheduler and TP collectives for the experiment."""

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        pc = vllm_config.parallel_config
        mc = vllm_config.model_config
        if (pc.tensor_parallel_size, pc.data_parallel_size, pc.pipeline_parallel_size) != (4, 1, 1):
            raise ValueError("Expected tensor_parallel_size=4, data_parallel_size=1, pipeline_parallel_size=1")
        if (not pc.enable_expert_parallel or pc.use_sequence_parallel_moe or pc.enable_eplb
                or pc.enable_dbo or pc.decode_context_parallel_size != 1
                or pc.expert_placement_strategy != "linear"):
            raise ValueError("Expected replicated-token linear EP4 layout with EPLB/DBO disabled")
        if (not mc.enforce_eager or mc.dtype != torch.bfloat16 or vllm_config.quant_config is not None
                or vllm_config.lora_config is not None or vllm_config.speculative_config is not None):
            raise ValueError("Expected eager BF16 Qwen3 with standard checkpoint weights and generation")
        hf = mc.hf_text_config
        if (hf.num_experts, hf.num_experts_per_tok, hf.norm_topk_prob) != (128, 8, True):
            raise ValueError("Expected Qwen3-A3B 128 experts, k=8 and normalized original weights")
        gamma = float(os.environ.get("QWEN_ED_GAMMA", "1"))
        policy = os.environ["QWEN_ED_POLICY"]
        groups = int(os.environ.get("QWEN_ED_GROUPS", "1"))
        default_cutoff = "0" if policy in {"td", "local_ed", "global_ed"} else "0.0625"
        min_weight = float(os.environ.get("QWEN_ED_MIN_WEIGHT", default_cutoff))
        if policy in FAST_ROUTER_POLICIES | QUALITY_POLICIES and groups != 1:
            raise ValueError("v2 window routing requires groups=1")
        if not math.isfinite(gamma) or gamma <= 0 or groups <= 0:
            raise ValueError("QWEN_ED_GAMMA and QWEN_ED_GROUPS must be positive")
        if not 0 <= min_weight <= 1:
            raise ValueError("QWEN_ED_MIN_WEIGHT must be within [0, 1]")
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        if policy in READOUT_POLICIES:
            install_readout_capture()
        for layer_id, layer in enumerate(self.model.layers):
            block = layer.mlp
            if not isinstance(block, Qwen3MoeSparseMoeBlock):
                raise ValueError("Expected a Qwen3 MoE block in every decoder layer")
            experts = block.experts
            if (block.ep_size != 4 or block.n_local_physical_experts != 32
                    or block.n_redundant_experts or block.is_sequence_parallel
                    or not experts.renormalize or experts.top_k != 8):
                raise ValueError("Unexpected Qwen3 expert placement or weight normalization")
            if (experts.quant_method.flashinfer_cutlass_moe_enabled
                    or experts.quant_method.rocm_aiter_moe_enabled):
                raise ValueError("Expected standard CUDA expert weight order. Set VLLM_USE_FLASHINFER_MOE_FP16=0.")
            e, h, i = 32, hf.hidden_size, hf.moe_intermediate_size
            if (experts.w13_weight.shape != (e, 2 * i, h) or experts.w2_weight.shape != (e, h, i)
                    or experts.w13_weight.dtype != torch.bfloat16 or experts.w2_weight.dtype != torch.bfloat16
                    or experts.w13_weight.device.type != "cuda" or h % 64 or i % 64):
                raise ValueError("Unexpected CUDA BF16 expert parameter layout")
            block._ed_settings = policy, gamma, groups, min_weight, layer_id, len(self.model.layers)
            block._ed_audit = os.environ.get("QWEN_ED_AUDIT_DIR") if layer_id == 0 else None
            # Keep original nn.Module and parameter names for vLLM's checkpoint loader.
            block.forward = MethodType(_capacity_forward, block)
