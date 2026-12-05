"""One reduction writes each occupied expert slot directly to the dispatch plan."""
import triton
import triton.language as tl


@triton.jit
def _select_kernel(P, D, I, W, N, C, OUT_STRIDE, SOURCE_OFFSET, SLOT_START,
                   SHIFT, PITCH: tl.constexpr, LOCAL_E: tl.constexpr,
                   GROUPS: tl.constexpr, EXPERTS_PER_GROUP: tl.constexpr,
                   CHUNKS: tl.constexpr, BS: tl.constexpr, BW: tl.constexpr,
                   BE: tl.constexpr):
    group_chunk = tl.program_id(0)
    group = group_chunk // CHUNKS
    residue = (group + SHIFT) % GROUPS
    member_count = (N + GROUPS - 1 - residue) // GROUPS
    slot = tl.program_id(1) * BS + tl.arange(0, BS)
    # Promote the product as an independent safeguard for long prompt batches.
    start = (slot.to(tl.int64) * member_count // C).to(tl.int32)
    stop = ((slot.to(tl.int64) + 1) * member_count // C).to(tl.int32)
    lane = tl.arange(0, BW)
    pos = start[:, None] + lane[None, :]
    row = residue + pos * GROUPS
    in_group = (group_chunk % CHUNKS) * BE + tl.arange(0, BE)
    expert = group * EXPERTS_PER_GROUP + in_group
    legal = (slot[:, None] < C) & (pos < stop[:, None])
    good_e = in_group < EXPERTS_PER_GROUP
    scores = tl.load(P + row[:, :, None] * PITCH + expert[None, None, :],
                     mask=legal[:, :, None] & good_e[None, None, :], other=-float("inf"))
    highest = tl.max(scores, axis=1)
    # Earliest winner also matches torch.max on tied, finite input scores.
    winning_lane = tl.min(tl.where(scores == highest[:, None, :],
                                   lane[None, :, None], BW), axis=1)
    selected = residue + (start[:, None] + winning_lane) * GROUPS
    active = (slot[:, None] < C) & good_e[None, :]
    denominator = tl.load(D + selected, mask=active, other=1.0)
    out = expert[None, :] * OUT_STRIDE + SLOT_START + slot[:, None]
    tl.store(I + out, selected + SOURCE_OFFSET, mask=active)
    tl.store(W + out, highest / denominator, mask=active)


def select_slots(scores, denom, ids, weights, slot_start, offset, capacity, groups, shift):
    n, local = scores.shape
    per_group = local // groups
    width = triton.next_power_of_2(triton.cdiv(triton.cdiv(n, groups), capacity))
    be = min(16, triton.next_power_of_2(per_group))
    bs = min(32, max(1, 2048 // (width * be)))
    chunks = triton.cdiv(per_group, be)
    grid = (groups * chunks, triton.cdiv(capacity, bs))
    _select_kernel[grid](scores, denom, ids, weights, n, capacity, ids.stride(0),
                         offset, slot_start, shift, scores.stride(0), local,
                         groups, per_group, chunks, bs, width, be, num_warps=4)
