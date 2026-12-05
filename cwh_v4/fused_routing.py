"""Qwen3 EP4 router with Top-8 and the CWH physical mapping in one Triton launch."""
from functools import partial

import torch
import triton
import triton.language as tl

from .policy import salt_for


@triton.jit
def cwh_top8_map(LOGITS, WEIGHTS, PHYS_IDS, N, ROW_STRIDE, COL_STRIDE, SALT,
                 C: tl.constexpr, W: tl.constexpr, H: tl.constexpr,
                 THRESHOLD: tl.constexpr, NORMALIZE: tl.constexpr, BLOCK_ROWS: tl.constexpr):
    rows = tl.program_id(0) * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)
    expert = tl.arange(0, 128)
    raw = tl.load(LOGITS + rows[:, None]*ROW_STRIDE + expert[None, :]*COL_STRIDE,
                  rows[:, None] < N, other=0).to(tl.float32)
    exponent = tl.exp(raw - tl.max(raw, 1)[:, None])
    probability = exponent / tl.sum(exponent, 1)[:, None]

    # Nonnegative FP32 bits sort monotonically. Use low expert ID as tie-break.
    # Preserve logical ranking even when two selected IDs map to the same W.
    key = (probability.to(tl.uint32, bitcast=True).to(tl.uint64) << 7) | (127-expert[None, :]).to(tl.uint64)
    top = tl.topk(key, 8, dim=1)
    logical = 127 - (top & 127).to(tl.int32)
    weights = (top >> 7).to(tl.uint32).to(tl.float32, bitcast=True)
    if NORMALIZE:
        weights = weights / tl.sum(weights, 1)[:, None]

    physical = tl.where(logical == C, W, logical)
    if THRESHOLD == 16777216:
        physical = tl.where(logical == H, C, physical)
    elif THRESHOLD > 0:
        hashed = rows.to(tl.uint32) + SALT.to(tl.uint32)
        hashed = (hashed ^ (hashed >> 16)) * 0x7feb352d
        hashed = (hashed ^ (hashed >> 15)) * 0x846ca68b
        move = ((hashed ^ (hashed >> 16)) & 0xffffff) < THRESHOLD
        physical = tl.where((logical == H) & move[:, None], C, physical)

    offsets = rows[:, None]*8 + tl.arange(0, 8)[None, :]
    tl.store(WEIGHTS + offsets, weights, rows[:, None] < N)
    tl.store(PHYS_IDS + offsets, physical, rows[:, None] < N)


def _route(hidden_states, logits, topk, renormalize, call, *, constants, layer):
    if logits.ndim != 2 or logits.shape != (hidden_states.shape[0], 128) or topk != 8:
        raise ValueError('Fused CWH requires Qwen3 Top-8 with 128 logical experts')
    if (not logits.is_cuda or logits.device != hidden_states.device
            or logits.dtype not in (torch.bfloat16, torch.float16, torch.float32)):
        raise ValueError('Fused CWH requires CUDA floating point router logits')
    rows = logits.shape[0]
    weights = torch.empty((rows,8),device=logits.device,dtype=torch.float32)
    ids = torch.empty((rows,8),device=logits.device,dtype=torch.int32)
    if rows:
        c,w,h,threshold = constants
        salt = salt_for(layer,call) if 0 < threshold < 1 << 24 else 0
        cwh_top8_map[(triton.cdiv(rows,4),)](
            logits, weights, ids, rows, logits.stride(0), logits.stride(1), salt,
            c,w,h,threshold,bool(renormalize),4,num_warps=4)
    return weights,ids


def bind_route(cfg, fraction=None):
    p = float(cfg['replica_fraction'] if fraction is None else fraction)
    if not cfg['enabled'] or not 0. <= p <= 1.:
        raise ValueError('Expected an enabled CWH layer and a valid replica fraction')
    constants = (cfg['cold'],cfg['warm'],cfg['hot'],int(p*(1 << 24)))
    return partial(_route,constants=constants,layer=cfg['layer'])
