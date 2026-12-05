"""routing_control/combined.py against the originals' own reference oracles.

GED: capacity_aware/.../protected_route._reference + rank_route._reference
(policy top4_ed), one source, each 32-expert shard as their EP4 rank.
CWH: cold_to_warm/cwh_v4/policy.reference_ids (mode ratio).
Run: python -m pytest tests/test_combined_routing.py  (CPU, or CUDA if present)
"""
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "capacity_aware" / "vllm" / "runtime"))
from vllm_global_drop import protected_route, rank_route  # noqa: E402

from routing_control import combined  # noqa: E402

DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
POLICY = ROOT / "cold_to_warm" / "policies" / "qwen3_v46.json"


def stock_top8(logits):
    probs = logits.float().softmax(-1)
    w, ids = probs.topk(8, dim=-1)
    return w / w.sum(-1, keepdim=True), ids


def routes_from_token_major(w, ids):
    out = {}
    for t in range(ids.shape[0]):
        for k in range(ids.shape[1]):
            e = int(ids[t, k])
            if e >= 0:
                assert (t, e) not in out, "duplicate route"
                out[(t, e)] = float(w[t, k])
    return out


def reference_routes(logits, gamma, min_weight):
    logits = logits.cpu()
    probs = logits.float().softmax(-1)
    ws, ids = stock_top8(logits)
    perm = logits.gather(1, ids).argsort(dim=1, descending=True, stable=True)
    ids, ws = ids.gather(1, perm), ws.gather(1, perm)
    out = {}
    for r in range(4):
        first = 32 * r
        noms = rank_route._reference(logits, first, 32, 1, gamma, min_weight, 1)
        e_ids, e_ws, valid = protected_route._reference(
            probs, ids, ws, noms, torch.empty(0, dtype=torch.long), first, 32, 1,
            gamma, True)
        for e in range(32):
            for j in range(e_ids.shape[1]):
                if valid[e, j]:
                    out[(int(e_ids[e, j]), first + e)] = float(e_ws[e, j])
    return out


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("n,gamma,dtype", [(64, 1.5, torch.float32), (256, 1.5, torch.bfloat16),
                                           (300, 1.0, torch.bfloat16), (97, 2.0, torch.float32),
                                           (1024, 1.5, torch.bfloat16)])
def test_ged_matches_reference(device, n, gamma, dtype):
    g = torch.Generator().manual_seed(n)
    # Skewed logits so some experts overflow their capacity.
    bias = torch.linspace(2, -2, 128)[torch.randperm(128, generator=g)]
    logits = (torch.randn(n, 128, generator=g) * 1.5 + bias).to(dtype)
    ws, ids = stock_top8(logits)
    w, out = combined.ged_route(logits.to(device), ws.to(device), ids.to(device),
                                gamma=gamma, min_weight=0.0625)
    mine = routes_from_token_major(w.cpu(), out.cpu())
    ref = reference_routes(logits, gamma, 0.0625)
    assert mine.keys() == ref.keys()
    for k in ref:
        assert mine[k] == pytest.approx(ref[k], rel=1e-5, abs=1e-7)
    cap = combined.ged_capacity(n, gamma)
    load = torch.bincount(out[out >= 0].cpu(), minlength=128)
    assert int(load.max()) <= cap


@pytest.mark.parametrize("device", DEVICES)
def test_ged_tiny_batch_is_stock(device):
    logits = torch.randn(5, 128)
    ws, ids = stock_top8(logits)
    w, out = combined.ged_route(logits.to(device), ws.to(device), ids.to(device),
                                gamma=1.5, min_weight=0.0625)
    assert torch.equal(out.cpu(), ids) and torch.allclose(w.cpu(), ws)


@pytest.mark.parametrize("device", DEVICES)
def test_ged_padding_rows(device):
    """Padding rows get no route and do not change the real rows' routes."""
    g = torch.Generator().manual_seed(1)
    logits = torch.randn(200, 128, generator=g)
    ws, ids = stock_top8(logits)
    real = combined.ged_route(logits[:150].to(device), ws[:150].to(device),
                              ids[:150].to(device), gamma=1.5, min_weight=0.0625)
    valid = torch.arange(200) < 150
    padded = combined.ged_route(logits.to(device), ws.to(device), ids.to(device), gamma=1.5,
                                min_weight=0.0625, valid_rows=valid.to(device))
    assert (padded[1][150:] == -1).all()
    assert routes_from_token_major(*[x.cpu() for x in real]) == \
        routes_from_token_major(padded[0][:150].cpu(), padded[1][:150].cpu())


def _settings_cwh():
    import os
    os.environ["MOE_CWH_POLICY"] = str(POLICY)
    try:
        return combined.Settings()
    finally:
        del os.environ["MOE_CWH_POLICY"]


@pytest.mark.parametrize("device", DEVICES)
def test_cwh_mapping_matches_reference(device):
    s = _settings_cwh()
    pol = combined._load_cwh_policy_module()
    g = torch.Generator().manual_seed(2)
    for layer in range(48):
        cwh = s.cwh_layer(layer)
        if cwh is None:
            assert not s.policies[layer]["enabled"]
            continue
        cfg = s.policies[layer]
        logits = torch.randn(512, 128, generator=g)
        logits[:, cfg["hot"]] += 3   # make C and H frequent
        logits[::3, cfg["cold"]] += 4
        _, ids = stock_top8(logits)
        mine = combined.cwh_map_ids(ids.to(device), cwh).cpu().tolist()
        ref = pol.reference_ids(ids.tolist(), cfg, mode="ratio", call=1)
        assert mine == ref, layer


@pytest.mark.parametrize("device", DEVICES)
def test_ged_with_cwh(device):
    """Combined: per-slot capacity holds; C's slot only takes moved H rows."""
    s = _settings_cwh()
    layer = 5
    cfg = s.policies[layer]
    cwh = s.cwh_layer(layer)
    g = torch.Generator().manual_seed(3)
    logits = torch.randn(512, 128, generator=g)
    logits[:, cfg["hot"]] += 3
    logits[::4, cfg["cold"]] += 4
    ws, ids = stock_top8(logits)
    w, out = combined.ged_route(logits.to(device), ws.to(device), ids.to(device), gamma=1.5,
                                min_weight=0.0625, cwh=cwh)
    out, w = out.cpu(), w.cpu()
    cap = combined.ged_capacity(512, 1.5)
    assert int(torch.bincount(out[out >= 0], minlength=128).max()) <= cap
    moved = combined.cwh_moved_rows(512, cwh, "cpu")
    rows_c = (out == cfg["cold"]).any(1)
    assert not (rows_c & ~moved).any()            # slot C holds only H's copy
    rows_h = (out == cfg["hot"]).any(1)
    assert not (rows_h & moved).any()
    routes_from_token_major(w, out)              # no duplicate routes per token
    # A token with C and W in its top-4 gets one W route with both weights.
    probs = logits.softmax(-1)
    both = [t for t in range(512)
            if {cfg["cold"], cfg["warm"]} <= set(ids[t, :4].tolist())]
    for t in both:
        k = (out[t] == cfg["warm"]).nonzero()
        if len(k):
            sel = ids[t].tolist()
            expect = ws[t, sel.index(cfg["cold"])] + ws[t, sel.index(cfg["warm"])]
            assert float(w[t, k[0, 0]]) == pytest.approx(float(expect), rel=1e-5)
    assert probs is not None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Triton router needs CUDA")
@pytest.mark.parametrize("n,gamma,layer,pad", [(5, 1.5, None, 0), (16, 1.5, None, 0),
                                               (37, 1.0, 5, 3), (256, 1.5, None, 0),
                                               (256, 1.5, 5, 20), (300, 2.0, 13, 0),
                                               (1024, 1.5, 1, 0), (4096, 1.5, None, 100),
                                               (8192, 1.5, 32, 0), (16384, 1.0, None, 7)])
def test_triton_matches_torch(n, gamma, layer, pad):
    from routing_control.ged_triton import ged_route_triton
    cwh = _settings_cwh().cwh_layer(layer) if layer is not None else None
    g = torch.Generator().manual_seed(n + (layer or 0))
    bias = torch.linspace(2, -2, 128)[torch.randperm(128, generator=g)]
    logits = (torch.randn(n, 128, generator=g) * 1.5 + bias).to(torch.bfloat16).cuda()
    ws, ids = stock_top8(logits)
    ids = ids.int()
    valid = (torch.arange(n) < n - pad).cuda() if pad else None
    kw = dict(gamma=gamma, min_weight=0.0625, cwh=cwh, valid_rows=valid)
    a = combined.ged_route(logits, ws, ids, **kw)
    b = ged_route_triton(logits, ws, ids, **kw)
    ra = routes_from_token_major(a[0].cpu(), a[1].cpu())
    rb = routes_from_token_major(b[0].cpu(), b[1].cpu())
    assert ra.keys() == rb.keys()
    for k in ra:
        assert rb[k] == pytest.approx(ra[k], rel=1e-5, abs=1e-7)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Triton needs CUDA")
def test_cwh_triton_map():
    from routing_control.ged_triton import cwh_map_triton
    s = _settings_cwh()
    for layer in (1, 5, 13, 35):
        cwh = s.cwh_layer(layer)
        cfg = s.policies[layer]
        logits = torch.randn(777, 128)
        logits[:, cfg["hot"]] += 3
        logits[::3, cfg["cold"]] += 4
        _, ids = stock_top8(logits)
        ids = ids.int()
        ids[-5:] = -1
        ref = combined.cwh_map_ids(ids.long(), cwh)
        ref = torch.where(ids < 0, -1, ref)
        assert torch.equal(cwh_map_triton(ids.cuda(), cwh).cpu().long(), ref)
