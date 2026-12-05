"""Apply vLLM's BF16 batched Triton expert kernel to variable fan-out routes."""
import torch

from vllm.model_executor.layers.fused_moe.fused_batched_moe import (
    invoke_moe_batched_triton_kernel,
)
from vllm.triton_utils import tl, triton


@triton.jit
def _combine(expert_output, token_ids, weights, counts, output, slots: tl.constexpr,
             id_stride, weight_stride, hidden: tl.constexpr, block: tl.constexpr):
    slot = tl.program_id(0)
    expert = tl.program_id(1)
    if slot < tl.load(counts + expert):
        token = tl.load(token_ids + expert * id_stride + slot)
        weight = tl.load(weights + expert * weight_stride + slot)
        h = tl.arange(0, block)
        offset = (expert * slots + slot).to(tl.int64) * hidden + h
        values = tl.load(expert_output + offset, mask=h < hidden, other=0)
        tl.atomic_add(output + token.to(tl.int64) * hidden + h,
                      values.to(tl.float32) * weight, mask=h < hidden,
                      sem="relaxed")


def _project(inputs, expert_weights, counts):
    result = inputs.new_empty((*inputs.shape[:2], expert_weights.size(1)))
    # Qwen3-A3B projection dimensions are multiples of 64.
    invoke_moe_batched_triton_kernel(
        A=inputs, B=expert_weights, C=result, expert_num_tokens=counts,
        compute_type=tl.bfloat16, A_scale=None, B_scale=None, B_zp=None,
        use_fp8_w8a8=False, use_int8_w8a16=False, use_int4_w4a16=False,
        config={"BLOCK_SIZE_M": 32, "BLOCK_SIZE_N": 64, "BLOCK_SIZE_K": 32},
        per_act_token_quant=False,
    )
    return result


def local_moe(hidden, w13, w2, token_ids, weights, valid, chunk=512):
    """Return this rank's partial output, reducing routes in FP32.

    The GEMMs skip tiles above the per-expert count. Packing, gather and
    activation still incur some work on padding. Token ids on invalid routes
    must be safe indices. The combine kernel skips invalid slots entirely.
    """
    if chunk <= 0:
        raise ValueError("chunk must be positive")
    experts, slots = token_ids.shape
    hidden_size = hidden.size(1)
    result = torch.zeros(hidden.shape, dtype=torch.float32, device=hidden.device)
    if slots == 0:
        return result.to(hidden.dtype)
    # Source slices can each end in padding. Put valid slots into one prefix
    # per expert, preserving their order and keeping counts on the GPU.
    order = torch.argsort(valid.to(torch.uint8), dim=1, descending=True, stable=True)
    ids = token_ids.gather(1, order)
    scalars = weights.gather(1, order)
    lengths = valid.sum(1, dtype=torch.int32)
    for start in range(0, slots, chunk):
        end = min(slots, start + chunk)
        width = end - start
        counts = torch.clamp(lengths - start, min=0, max=width)
        rows = ids[:, start:end]
        chunk_weights = scalars[:, start:end]
        inputs = hidden.index_select(0, rows.reshape(-1)).view(experts, width, hidden_size)
        gate_up = _project(inputs, w13, counts)
        activation = hidden.new_empty((experts, width, w2.size(2)))
        torch.ops._C.silu_and_mul(activation.view(-1, w2.size(2)), gate_up.view(-1, w13.size(1)))
        expert_output = _project(activation, w2, counts)
        _combine[(width, experts)](
            expert_output, rows, chunk_weights, counts, result,
            width, rows.stride(0), chunk_weights.stride(0), hidden_size,
            triton.next_power_of_2(hidden_size),
        )
    return result.to(hidden.dtype)
