"""Triton GED (+ CWH) router: same routes as combined.ged_route, two launches.

_rows (one program per BR rows): probabilities, CWH mapping, rank of the
  stock top-8 by gate logit, the merged top-4 slots/weights, the best slot of
  each 32-slot group (nominee), and the output initialised to -1 (or the stock
  top-8 when the capacity is 0).
_slots (one program per physical slot, the whole source in registers): window
  winners of the nominations (segmented max as two prefix scans), the cap-th
  largest candidate key (bitwise search, only on overloaded slots), and the kept routes written to fixed output
  positions: top-4 rank r -> column r, nominee of group g -> column 4 + g, so
  no two programs write the same place.
"""
import torch
import triton
import triton.language as tl

MAX_ROWS = 16384


@triton.jit
def _rows(LOGITS, LS0, IDS, WS, VALID, NREAL, GAMMA,
          P_OUT, DENOM, T4S, T4W, NOMS, OUT_IDS, OUT_W, n,
          C: tl.constexpr, W: tl.constexpr, H: tl.constexpr, THRESH: tl.constexpr,
          SALT: tl.constexpr, HAS_CWH: tl.constexpr, BR: tl.constexpr):
    rows = tl.program_id(0) * BR + tl.arange(0, BR)
    rin = rows < n
    col = tl.arange(0, 128)
    x = tl.load(LOGITS + rows[:, None] * LS0 + col[None, :], rin[:, None], other=0.).to(tl.float32)
    mx = tl.max(x, 1)
    ex = tl.exp(x - mx[:, None])
    tot = tl.sum(ex, 1)
    p = ex / tot[:, None]
    valid = (tl.load(VALID + rows, rin, other=0) != 0) & rin

    k8 = tl.arange(0, 8)
    ids = tl.load(IDS + rows[:, None] * 8 + k8[None, :], rin[:, None], other=0).to(tl.int32)
    ids = tl.where(ids < 0, 0, ids)
    ws = tl.load(WS + rows[:, None] * 8 + k8[None, :], rin[:, None], other=0.)
    lg = tl.load(LOGITS + rows[:, None] * LS0 + ids, rin[:, None], other=0.).to(tl.float32)
    pk = tl.exp(lg - mx[:, None]) / tot[:, None]
    denom = tl.sum(pk, 1)

    if HAS_CWH:
        r64 = rows.to(tl.int64)
        hx = (r64 + SALT) & 0xFFFFFFFF
        hx = ((hx ^ (hx >> 16)) * 0x7FEB352D) & 0xFFFFFFFF
        hx = ((hx ^ (hx >> 15)) * 0x846CA68B) & 0xFFFFFFFF
        moved = ((hx ^ (hx >> 16)) & 0xFFFFFF) < THRESH
        pc = tl.sum(tl.where(col[None, :] == C, p, 0.), 1)
        ph = tl.sum(tl.where(col[None, :] == H, p, 0.), 1)
        p = tl.where(col[None, :] == W, p + pc[:, None], p)
        p = tl.where(col[None, :] == C, tl.where(moved, ph, 0.)[:, None], p)
        p = tl.where(col[None, :] == H, tl.where(moved, 0., ph)[:, None], p)
        mapped = tl.where(ids == C, W, ids)
        mapped = tl.where((ids == H) & moved[:, None], C, mapped)
    else:
        mapped = ids
    tl.store(P_OUT + rows[:, None] * 128 + col[None, :], p, rin[:, None])
    tl.store(DENOM + rows, denom, rin)

    # Rank of each stock entry by gate logit; ties keep the supplied order.
    a = tl.reshape(lg, (BR, 8, 1))
    b = tl.reshape(lg, (BR, 1, 8))
    ka = tl.reshape(k8, (1, 8, 1))
    kb = tl.reshape(k8, (1, 1, 8))
    before = (b > a) | ((b == a) & (kb < ka))
    rank = tl.sum(before.to(tl.int32), 2)                    # [BR, 8]
    # Merge entries that map to the same slot (CWH: C and W) inside the top-4:
    # the best rank keeps the slot and the summed weight.
    top = rank < 4
    ma = tl.reshape(mapped, (BR, 8, 1))
    mb = tl.reshape(mapped, (BR, 1, 8))
    ra = tl.reshape(rank, (BR, 8, 1))
    rb = tl.reshape(rank, (BR, 1, 8))
    tb = tl.reshape(top, (BR, 1, 8))
    same = (ma == mb) & tb
    wsum = tl.sum(tl.where(same, tl.reshape(ws, (BR, 1, 8)), 0.), 2)
    dup_better = tl.sum((same & (rb < ra)).to(tl.int32), 2) > 0
    lead = top & ~dup_better
    for r in tl.static_range(4):
        at = rank == r
        s = tl.sum(tl.where(at, mapped, 0), 1)
        keep = tl.sum(tl.where(at & lead, 1, 0), 1) > 0
        wr = tl.sum(tl.where(at, wsum, 0.), 1)
        tl.store(T4S + rows * 4 + r, tl.where(keep & valid, s, -1), rin)
        tl.store(T4W + rows * 4 + r, wr, rin)

    # Nominee: the best slot of each 32-slot group (ties: lower slot).
    pg = tl.reshape(p, (BR, 4, 32))
    best = tl.argmax(pg, 2, tie_break_left=True) + tl.arange(0, 4)[None, :] * 32
    g4 = tl.arange(0, 4)
    tl.store(NOMS + rows[:, None] * 4 + g4[None, :], best, rin[:, None])

    # Output: -1 everywhere, or the stock top-8 when every capacity is 0.
    n_real = tl.load(NREAL)
    capf = tl.floor(GAMMA * n_real.to(tl.float64) * 8 / 128)
    stock = (capf < 1.0) & valid
    out_ids = tl.where(stock[:, None], mapped, -1)
    out_w = tl.where(stock[:, None], ws, 0.)
    tl.store(OUT_IDS + rows[:, None] * 8 + k8[None, :], out_ids, rin[:, None])
    tl.store(OUT_W + rows[:, None] * 8 + k8[None, :], out_w, rin[:, None])


@triton.jit
def _seg_max(a_w, a_k, b_w, b_k):
    return b_w, tl.where(a_w == b_w, tl.maximum(a_k, b_k), b_k)


@triton.jit
def _slots(P, DENOM, T4S, T4W, NOMS, VALID, NREAL, GAMMA, MIN_W, OUT_IDS, OUT_W, n,
           NP: tl.constexpr):
    e = tl.program_id(0)
    g = e // 32
    n_real = tl.load(NREAL).to(tl.int64)
    cap = tl.floor(GAMMA * n_real.to(tl.float64) * 8 / 128).to(tl.int64)
    cap = tl.minimum(cap, n_real)
    if cap < 1:
        return
    t = tl.arange(0, NP)
    tin = t < n
    valid = (tl.load(VALID + t, tin, other=0) != 0) & tin
    p = tl.load(P + t * 128 + e, tin, other=0.)
    denom = tl.load(DENOM + t, tin, other=1.)
    pbits = p.to(tl.int32, bitcast=True).to(tl.int64)
    rowkey = (0xFFFFFF - t).to(tl.int64)

    prio = tl.zeros([NP], tl.int64)
    rbest = tl.zeros([NP], tl.int32)
    for r in tl.static_range(4):
        hit = tl.load(T4S + t * 4 + r, tin, other=-1) == e
        prio = tl.where(hit, 5 - r, prio)
        rbest = tl.where(hit, r, rbest)
    nominated = (tl.load(NOMS + t * 4 + g, tin, other=-1) == e) & valid

    nom_key = tl.where(nominated, (pbits << 24) | rowkey, 0)
    window = ((t.to(tl.int64) + 1) * cap - 1) // tl.maximum(n_real, 1)
    _, fwd = tl.associative_scan((window, nom_key), 0, _seg_max)
    _, bwd = tl.associative_scan((window, nom_key), 0, _seg_max, reverse=True)
    win_max = tl.maximum(fwd, bwd)
    nom_w = p / denom
    chosen = nominated & (nom_key == win_max) & (nom_w >= MIN_W)

    priority = tl.where(prio > 0, prio, chosen.to(tl.int64))
    priority = tl.where(valid, priority, 0)
    key = tl.where(priority > 0, (priority << 56) | (pbits << 24) | rowkey, 0)
    # The cap-th largest key (keys are distinct: the row is in the low bits).
    # Only an overloaded slot searches: bit by bit, 59 count passes.
    thr = tl.full((), 1, tl.int64)
    if tl.sum((key > 0).to(tl.int32), 0) > cap:
        thr = tl.full((), 0, tl.int64)
        for b in tl.static_range(58, -1, -1):
            cand = thr | (tl.full((), 1, tl.int64) << b)
            if tl.sum((key >= cand).to(tl.int32), 0) >= cap:
                thr = cand
    kept = (key > 0) & (key >= thr)

    pos = tl.where(prio > 0, rbest, 4 + g)
    w = tl.where(prio > 0, tl.load(T4W + t * 4 + rbest, tin & (prio > 0), other=0.), nom_w)
    tl.store(OUT_IDS + t * 8 + pos, tl.zeros([NP], tl.int32) + e, kept)
    tl.store(OUT_W + t * 8 + pos, w, kept)


def ged_route_triton(logits, weights, ids, *, gamma, min_weight, cwh=None, valid_rows=None):
    """Same contract as combined.ged_route; ids out are int32."""
    n = logits.shape[0]
    dev = logits.device
    out_ids = torch.empty(n, 8, dtype=torch.int32, device=dev)
    out_w = torch.empty(n, 8, dtype=torch.float32, device=dev)
    if n == 0:
        return out_w, out_ids
    assert n <= MAX_ROWS and logits.shape[1] == 128 and logits.stride(1) == 1
    if valid_rows is None:
        valid = torch.ones(n, dtype=torch.int8, device=dev)
        n_real = torch.full((1,), n, dtype=torch.int32, device=dev)
    else:
        valid = valid_rows.to(torch.int8)
        n_real = valid.sum(dtype=torch.int32).reshape(1)
    probs = torch.empty(n, 128, dtype=torch.float32, device=dev)
    denom = torch.empty(n, dtype=torch.float32, device=dev)
    t4s = torch.empty(n, 4, dtype=torch.int32, device=dev)
    t4w = torch.empty(n, 4, dtype=torch.float32, device=dev)
    noms = torch.empty(n, 4, dtype=torch.int32, device=dev)
    c, w, h, thresh, salt = cwh if cwh is not None else (0, 0, 0, 0, 0)
    BR = 16
    _rows[(triton.cdiv(n, BR),)](
        logits, logits.stride(0), ids.contiguous(), weights.float().contiguous(), valid,
        n_real, float(gamma), probs, denom, t4s, t4w, noms, out_ids, out_w, n,
        C=c, W=w, H=h, THRESH=thresh, SALT=salt, HAS_CWH=cwh is not None, BR=BR,
        num_warps=4)
    cap_max = min(n, int(gamma * n * 8 / 128))
    if cap_max >= 1:
        NP = triton.next_power_of_2(n)
        _slots[(128,)](probs, denom, t4s, t4w, noms, valid, n_real, float(gamma),
                       float(min_weight), out_ids, out_w, n, NP=NP,
                       num_warps=4 if NP <= 1024 else 8 if NP <= 2048 else 16 if NP <= 4096 else 32)
    return out_w, out_ids


@triton.jit
def _cwh_map(IDS, OUT, numel, C: tl.constexpr, W: tl.constexpr, H: tl.constexpr,
             THRESH: tl.constexpr, SALT: tl.constexpr, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = offs < numel
    ids = tl.load(IDS + offs, m, other=-1)
    hx = ((offs // 8).to(tl.int64) + SALT) & 0xFFFFFFFF
    hx = ((hx ^ (hx >> 16)) * 0x7FEB352D) & 0xFFFFFFFF
    hx = ((hx ^ (hx >> 15)) * 0x846CA68B) & 0xFFFFFFFF
    moved = ((hx ^ (hx >> 16)) & 0xFFFFFF) < THRESH
    out = tl.where(ids == C, W, ids)
    out = tl.where((ids == H) & moved, C, out)
    tl.store(OUT + offs, out.to(OUT.dtype.element_ty), m)


def cwh_map_triton(ids, cwh):
    """CWH ids mapping of [n, 8] ids (padding -1 stays -1)."""
    assert ids.shape[1] == 8
    ids = ids.contiguous()
    out = torch.empty_like(ids)
    c, w, h, thresh, salt = cwh
    if ids.numel():
        _cwh_map[(triton.cdiv(ids.numel(), 1024),)](ids, out, ids.numel(), C=c, W=w, H=h,
                                                     THRESH=thresh, SALT=salt, BLOCK=1024)
    return out
