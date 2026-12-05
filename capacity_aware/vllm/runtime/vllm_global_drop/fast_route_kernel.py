"""Two CUDA launches for all source partitions and all local experts."""
import torch
import triton
import triton.language as tl


@triton.jit
def _top8_member(x, expert, nominee, score, K: tl.constexpr):
    beats = ((x > score[:, None]) |
             ((x == score[:, None]) & (expert[None, :] < nominee[:, None])))
    return tl.sum(beats.to(tl.int32), axis=1) < K


@triton.jit
def _row_stats(X, Stats, Nom, rows, stride_r, stride_e, first, own_begin, own_end,
               E: tl.constexpr, K: tl.constexpr, BR: tl.constexpr,
               LOCAL: tl.constexpr, NOM: tl.constexpr, LOCAL_ONLY: tl.constexpr):
    row = tl.program_id(0) * BR + tl.arange(0, BR)
    expert = tl.arange(0, E)
    x = tl.load(X + row[:, None] * stride_r + expert[None, :] * stride_e,
                mask=row[:, None] < rows, other=0).to(tl.float32)
    if NOM > 0:
        local_x = tl.where((expert[None, :] >= first) & (expert[None, :] < first + LOCAL),
                           x, -float("inf"))
        best = tl.argmax(local_x, axis=1, tie_break_left=True)
        if LOCAL_ONLY:
            own = (row >= own_begin) & (row < own_end)
            ok = own | _top8_member(x, expert, best, tl.max(local_x, axis=1), K)
            tl.store(Nom + row, tl.where(ok, best, -1), row < rows)
        else:
            tl.store(Nom + row, best, row < rows)
        if NOM == 2:
            rest = tl.where(expert[None, :] != best[:, None], local_x, -float("inf"))
            second = tl.argmax(rest, axis=1, tie_break_left=True)
            if LOCAL_ONLY:
                ok_second = own | _top8_member(x, expert, second, tl.max(rest, axis=1), K)
                tl.store(Nom + rows + row, tl.where(ok_second, second, -1), row < rows)
            else:
                tl.store(Nom + rows + row, second, row < rows)
    maximum = tl.max(x, axis=1)
    exp = tl.exp(x - maximum[:, None])
    total = tl.sum(exp, axis=1)
    selected = tl.sum(tl.topk(exp, K), axis=1)
    # Separate contiguous columns allow the next kernel to coalesce across
    # the token rows of an entire window. No [tokens,experts] score output.
    tl.store(Stats + row, maximum, row < rows)
    tl.store(Stats + rows + row, total, row < rows)
    tl.store(Stats + 2 * rows + row, selected, row < rows)


@triton.jit
def _take_windows(X, Stats, Nom, Ids, Weights, Valid, rows, stride_r, stride_e,
                  first, base, extra, small, large, slots, minimum,
                  LOCAL: tl.constexpr, BS: tl.constexpr, BW: tl.constexpr, BE: tl.constexpr,
                  NOM: tl.constexpr):
    source = tl.program_id(2)
    n = base + (source < extra).to(tl.int32)
    c = tl.where(source < extra, large, small)
    source_start = source * base + tl.minimum(source, extra)
    slot_start = source * small + tl.minimum(source, extra) * (large - small)
    slot = tl.program_id(0) * BS + tl.arange(0, BS)
    local = tl.program_id(1) * BE + tl.arange(0, BE)
    # The largest supported serving batch (32768 rows) fits int32 products;
    # int64 also handles inputs produced by larger standalone experiments.
    left = (slot.to(tl.int64) * n // tl.maximum(c, 1)).to(tl.int32)
    right = ((slot.to(tl.int64) + 1) * n // tl.maximum(c, 1)).to(tl.int32)
    lane = tl.arange(0, BW)
    pos = left[:, None] + lane[None, :]
    token = source_start + pos
    exists = (slot[:, None] < c) & (pos < right[:, None])
    maximum = tl.load(Stats + token, mask=exists, other=0)
    total = tl.load(Stats + rows + token, mask=exists, other=1.)
    expert = first + local
    values = tl.load(X + token[:, :, None] * stride_r + expert[None, None, :] * stride_e,
                     mask=exists[:, :, None] & (local[None, None, :] < LOCAL),
                     other=0.).to(tl.float32)
    prob = tl.exp(values - maximum[:, :, None]) / total[:, :, None]
    prob = tl.where(exists[:, :, None], prob, -float("inf"))
    if NOM > 0:
        chosen = tl.load(Nom + token, mask=exists, other=-1)
        proposed = chosen[:, :, None] == expert[None, None, :]
        if NOM == 2:
            second = tl.load(Nom + rows + token, mask=exists, other=-1)
            proposed = proposed | (second[:, :, None] == expert[None, None, :])
        prob = tl.where(proposed, prob, -float("inf"))
    best = tl.max(prob, axis=1)
    winner = tl.min(tl.where(prob == best[:, None, :], lane[None, :, None], BW), axis=1)
    selected = source_start + left[:, None] + winner
    keep = (slot[:, None] < c) & (local[None, :] < LOCAL)
    top_sum = tl.load(Stats + 2 * rows + selected, mask=keep, other=1.)
    full_sum = tl.load(Stats + rows + selected, mask=keep, other=1.)
    weight = best * full_sum / top_sum
    accept = weight >= minimum
    out = local[None, :] * slots + slot_start + slot[:, None]
    tl.store(Ids + out, selected, mask=keep)
    tl.store(Weights + out, tl.where(accept, weight, 0.), mask=keep)
    tl.store(Valid + out, accept, mask=keep)


def launch(logits, first, local, world, base, extra, small, large, slots, widest, minimum,
           nominations=0, local_only=False):
    rows = logits.size(0)
    stats = torch.empty((3, rows), device=logits.device, dtype=torch.float32)
    nom = torch.empty((nominations, rows), device=logits.device, dtype=torch.int32) if nominations else stats
    shape = (local, slots)
    ids = torch.empty(shape, device=logits.device, dtype=torch.long)
    weights = torch.empty(shape, device=logits.device, dtype=torch.float32)
    valid = torch.empty(shape, device=logits.device, dtype=torch.bool)
    own_begin = own_end = 0
    if local_only:
        owner = first // local
        own_begin = owner * base + min(owner, extra)
        own_end = own_begin + base + int(owner < extra)
    _row_stats[(triton.cdiv(rows, 8),)](logits, stats, nom, rows, *logits.stride(), first,
                                        own_begin, own_end, 128, 8, 8, local, nominations,
                                        local_only, num_warps=4)
    width = triton.next_power_of_2(widest)
    experts = min(16, triton.next_power_of_2(local))
    slot_block = min(16, max(1, 2048 // (width * experts)))
    grid = (triton.cdiv(max(small, large), slot_block), triton.cdiv(local, experts), world)
    _take_windows[grid](logits, stats, nom, ids, weights, valid, rows, *logits.stride(),
                        first, base, extra, small, large, slots, minimum,
                        local, slot_block, width, experts, nominations, num_warps=4)
    return ids, weights, valid
