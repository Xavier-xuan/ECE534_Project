"""All-expert, groups=1 window routing with lazy probability evaluation.

The optimized path fuses route selection and thresholding, preserving the
source quotas and Qwen normalization of the window policy. Finite FP32
rounding can change a winner when competing probabilities are nearly tied.
"""
import math

import torch


def stable_top8_ids(logits):
    """Return original top-8 IDs, breaking equal-logit ties by lower expert ID."""
    return logits.argsort(dim=-1, descending=True, stable=True)[:, :8]


def _geometry(logits, first_expert, local_experts, world_size, gamma, min_weight):
    if logits.ndim != 2 or logits.shape[1] != 128 or not logits.is_floating_point():
        raise ValueError("Expected floating-point Qwen3 logits [tokens, 128]")
    if world_size < 1 or local_experts * world_size != 128 or not (
            0 <= first_expert < 128 and first_expert % local_experts == 0):
        raise ValueError("Expected equal, contiguous expert shards")
    if not math.isfinite(gamma) or gamma < 0 or not 0 <= min_weight <= 1:
        raise ValueError("Invalid gamma or minimum route weight")

    rows = logits.shape[0]
    base, extra = divmod(rows, world_size)
    small = min(base, math.floor(gamma * base * 8 / 128))
    large = min(base + 1, math.floor(gamma * (base + 1) * 8 / 128)) if extra else small
    slots = extra * large + (world_size - extra) * small
    widest = max((base + small - 1) // small if small else 0,
                 (base + 1 + large - 1) // large if extra and large else 0)
    return base, extra, small, large, slots, widest


def _empty(logits, local):
    return tuple(torch.empty((local, 0), device=logits.device, dtype=dtype)
                 for dtype in (torch.long, torch.float32, torch.bool))


def route_fast(logits, *, first_expert, local_experts, world_size, gamma,
               min_weight, layer_id=0):
    """Return [local experts, allocated slots] token IDs, weights and validity.

    Inputs are finite floating-point logits for the 128 logical experts on
    replicated token rows. As in the original port, CUDA graph padding must
    already be excluded. Groups=1 uses the same windows in all layers.
    """
    base, extra, small, large, slots, widest = _geometry(
        logits, first_expert, local_experts, world_size, gamma, min_weight)
    if not slots:
        return _empty(logits, local_experts)
    if not logits.is_cuda or widest > 128:
        # The reference handles arbitrarily wide windows without a
        # single large register reduction; also supports CPU-only QA.
        from .routing import plan_routes
        return plan_routes(logits, first_expert=first_expert, local_experts=local_experts,
                           world_size=world_size, method="striped_ed", gamma=gamma, groups=1,
                           striped_kernel="torch", min_weight=min_weight)
    from .fast_route_kernel import launch
    return launch(logits, first_expert, local_experts, world_size, base, extra,
                  small, large, slots, widest, min_weight)
