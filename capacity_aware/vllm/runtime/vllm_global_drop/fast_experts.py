"""Expert-major BF16 execution with fused route gather, SwiGLU and weighted reduction."""
import torch
import triton
import triton.language as tl


@triton.jit
def _compact(IDS, WEIGHTS, VALID, PACKED_IDS, PACKED_WEIGHTS, COUNTS,
             WIDTH: tl.constexpr, BLOCK: tl.constexpr):
    # Each program owns one expert's complete route table. The inclusive scan gives
    # its active slots consecutive positions and preserves their input order.
    expert = tl.program_id(0)
    slot = tl.arange(0, BLOCK)
    source = expert * WIDTH + slot
    keep = tl.load(VALID + source, mask=slot < WIDTH, other=False)
    target = expert * WIDTH + tl.cumsum(keep.to(tl.int32), axis=0) - 1
    ids = tl.load(IDS + source, mask=keep, other=0)
    weights = tl.load(WEIGHTS + source, mask=keep, other=0.0)
    tl.store(PACKED_IDS + target, ids, mask=keep)
    tl.store(PACKED_WEIGHTS + target, weights, mask=keep)
    tl.store(COUNTS + expert, tl.sum(keep.to(tl.int32), axis=0))


@triton.jit
def _gate_up(HIDDEN, W13, IDS, COUNTS, ACTIVATION,
             SLOTS, START, WIDTH: tl.constexpr, H: tl.constexpr, I: tl.constexpr,
             BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid = tl.program_id(0)
    ntiles = tl.cdiv(I, BN)
    tiles_per_expert = ntiles * tl.cdiv(WIDTH, BM)
    expert = pid // tiles_per_expert
    tile_m = (pid % tiles_per_expert) // ntiles
    count = tl.minimum(tl.load(COUNTS + expert) - START, WIDTH)
    if tile_m * BM >= count:
        return
    row = tile_m * BM + tl.arange(0, BM)
    col = (pid % ntiles) * BN + tl.arange(0, BN)
    token = tl.load(IDS + expert * SLOTS + START + row, mask=row < count, other=0)
    k = tl.arange(0, BK)
    # Checkpoint order is [gate_proj; up_proj]. Each tensor-core tile
    # reuses its gathered activation for both projections.
    xptr = HIDDEN + token[:, None].to(tl.int64) * H + k[None, :]
    gptr = W13 + (expert * 2 * I + col[None, :]).to(tl.int64) * H + k[:, None]
    uptr = gptr + I * H
    gate = tl.full((BM, BN), 0, tl.float32)
    up = tl.full((BM, BN), 0, tl.float32)
    for _ in range(0, H // BK):
        x = tl.load(xptr, mask=row[:, None] < count, other=0)
        gw = tl.load(gptr, mask=col[None, :] < I, other=0)
        uw = tl.load(uptr, mask=col[None, :] < I, other=0)
        gate = tl.dot(x, gw, gate)
        up = tl.dot(x, uw, up)
        xptr += BK
        gptr += BK
        uptr += BK
    # Preserve BF16 rounding between projections and the activation, as in v1.
    gate = gate.to(tl.bfloat16).to(tl.float32)
    up = up.to(tl.bfloat16).to(tl.float32)
    activated = (gate * tl.sigmoid(gate) * up).to(tl.bfloat16)
    dest = (expert * WIDTH + row[:, None]).to(tl.int64) * I + col[None, :]
    tl.store(ACTIVATION + dest, activated, mask=(row[:, None] < count) & (col[None, :] < I))


@triton.jit
def _down_combine(ACTIVATION, W2, IDS, WEIGHTS, COUNTS, OUTPUT,
                  SLOTS, START, WIDTH: tl.constexpr, H: tl.constexpr, I: tl.constexpr,
                  BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid = tl.program_id(0)
    ntiles = tl.cdiv(H, BN)
    tiles_per_expert = ntiles * tl.cdiv(WIDTH, BM)
    expert = pid // tiles_per_expert
    tile_m = (pid % tiles_per_expert) // ntiles
    count = tl.minimum(tl.load(COUNTS + expert) - START, WIDTH)
    if tile_m * BM >= count:
        return
    row = tile_m * BM + tl.arange(0, BM)
    col = (pid % ntiles) * BN + tl.arange(0, BN)
    k = tl.arange(0, BK)
    aptr = ACTIVATION + (expert * WIDTH + row[:, None]).to(tl.int64) * I + k[None, :]
    bptr = W2 + (expert * H + col[None, :]).to(tl.int64) * I + k[:, None]
    acc = tl.full((BM, BN), 0, tl.float32)
    for _ in range(0, I // BK):
        a = tl.load(aptr, mask=row[:, None] < count, other=0)
        b = tl.load(bptr, mask=col[None, :] < H, other=0)
        acc = tl.dot(a, b, acc)
        aptr += BK
        bptr += BK
    token = tl.load(IDS + expert * SLOTS + START + row, mask=row < count, other=0)
    weight = tl.load(WEIGHTS + expert * SLOTS + START + row, mask=row < count, other=0)
    weighted = acc.to(tl.bfloat16).to(tl.float32) * weight[:, None]
    dest = token[:, None].to(tl.int64) * H + col[None, :]
    tl.atomic_add(OUTPUT + dest, weighted, mask=(row[:, None] < count) & (col[None, :] < H),
                  sem="relaxed")


def _pack_routes(token_ids, weights, valid):
    experts, slots = valid.shape
    # A single stable packing gives every expert exactly ceil(count/BM)
    # active row tiles across all aligned chunks. Keep scratch bounded on
    # unusually long prefills outside the validated 32K-token configuration.
    if slots > 8192:
        order = torch.argsort(valid.to(torch.uint8), dim=1, descending=True, stable=True)
        return (token_ids.gather(1, order).to(torch.int32),
                weights.gather(1, order).float(), valid.sum(1, dtype=torch.int32))
    ids = torch.empty_like(token_ids, dtype=torch.int32)
    ws = torch.empty_like(ids, dtype=torch.float32)
    counts = torch.empty((experts,), dtype=torch.int32, device=valid.device)
    _compact[(experts,)](token_ids, weights, valid, ids, ws, counts, slots,
                         triton.next_power_of_2(slots))
    return ids, ws, counts


def local_moe_fast(hidden, w13, w2, token_ids, weights, valid, chunk=512):
    """Return the local Qwen MoE contribution, bounded by E * chunk * I activations."""
    e, slots = token_ids.shape
    h, i = hidden.size(1), w2.size(2)
    if not 1 <= chunk <= 8192:
        raise ValueError("Expected chunk in [1, 8192]")
    if (hidden.dtype != torch.bfloat16 or w13.dtype != hidden.dtype or w2.dtype != hidden.dtype
            or not hidden.is_cuda or not (w13.is_contiguous() and w2.is_contiguous())
            or h % 32 or i % 32 or w13.shape != (e, 2*i, h) or w2.shape != (e, h, i)
            or token_ids.shape != weights.shape or valid.shape != weights.shape):
        raise ValueError("Expected contiguous BF16 expert weights, aligned dimensions, and aligned route tables")
    result = torch.zeros_like(hidden, dtype=torch.float32, memory_format=torch.contiguous_format)
    if slots == 0:
        return result.to(hidden.dtype)
    hidden = hidden.contiguous()
    token_ids, weights, valid = token_ids.contiguous(), weights.contiguous(), valid.contiguous()
    ids, ws, counts = _pack_routes(token_ids, weights, valid)
    for start in range(0, slots, chunk):
        width = min(chunk, slots - start)
        activation = hidden.new_empty((e, width, i))
        m, n, k = 32, 64, 32
        grid_up = (e * triton.cdiv(width, m) * triton.cdiv(i, n),)
        grid_down = (e * triton.cdiv(width, m) * triton.cdiv(h, n),)
        _gate_up[grid_up](hidden, w13, ids, counts, activation, slots, start, width, h, i, m, n, k)
        _down_combine[grid_down](activation, w2, ids, ws, counts, result, slots, start, width, h, i, m, n, k)
    return result.to(hidden.dtype)
