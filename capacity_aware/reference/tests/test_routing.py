import json

import pytest
import torch

from capacity_qwen.routing import build_plan, summarize_plan


def test_td_keeps_highest_probability_candidates_and_strict_cap():
    logits = torch.tensor([[6., 0., -2.], [5., 0., -2.], [4., 0., -2.], [0., 5., -2.]])
    plan = build_plan(logits, 1, capacity_factor=1)
    assert plan.capacity == 1
    assert plan.kept_mask.tolist() == [[True, False, False], [False] * 3, [False] * 3, [False, True, False]]
    assert torch.all(plan.kept_mask.sum(0) <= plan.capacity)


def test_ties_do_not_exceed_capacity():
    plan = build_plan(torch.zeros(64, 8), 2, capacity_factor=.5)
    assert plan.capacity == 8
    assert torch.all(plan.kept_mask.sum(0) <= 8)
    assert torch.all(plan.kept_mask <= plan.candidate_mask)


def test_ed_union_and_more_than_k_experts_without_duplicate_routes():
    logits = torch.tensor([[2., 1., 0., -1.]]).repeat(8, 1)
    plan = build_plan(logits, 1, "ed", capacity_factor=4, local_experts=[0, 1, 1, 2])
    assert plan.candidate_mask.sum().item() == 24
    assert plan.kept_mask.sum(1).max().item() == 3
    assert torch.all(plan.kept_mask[:, 3] == 0)
    single_gpu = build_plan(logits, 1, "ed", capacity_factor=4)
    assert single_gpu.kept_mask.all()


def test_zero_capacity_in_small_decode_batch():
    plan = build_plan(torch.randn(1, 128), 8, "td", 1.5)
    assert plan.capacity == 0
    assert not plan.kept_mask.any()
    assert not plan.weights.any()
    assert summarize_plan(plan)["zero_expert_fraction"] == 1


def test_normalization_is_original_topk_before_dropping():
    logits = torch.tensor([[3., 2., 0.], [5., 2., 0.], [3., 2., 0.]])
    base = build_plan(logits, 2, "baseline")
    td = build_plan(logits, 2, "td", .5)
    assert torch.allclose(base.weights.sum(1), torch.ones(3))
    assert torch.equal(td.weights[td.kept_mask], base.weights[td.kept_mask])
    paper = build_plan(logits, 2, "baseline", normalization="paper")
    assert torch.all(paper.weights.sum(1) < 1)
    ed = build_plan(logits, 2, "ed", 10)
    assert torch.all(ed.weights.sum(1) > 1)  # deliberate original denominator


def test_large_td_and_infinite_td_equal_baseline():
    logits = torch.randn(17, 16)
    base = build_plan(logits, 4, "baseline")
    for gamma in [4, float("inf")]:
        td = build_plan(logits, 4, "td", gamma)
        assert torch.equal(td.weights, base.weights)
        assert torch.equal(td.kept_mask, base.kept_mask)


def test_summary_counts_routes_and_is_json_friendly():
    plan = build_plan(torch.randn(16, 8), 2, "ed", 1.5)
    stats = summarize_plan(plan)
    assert stats["original_topk_routes"] == 32
    assert stats["candidate_routes"] == 128
    assert stats["kept_routes"] == sum(stats["expert_loads"])
    assert stats["kept_routes"] <= stats["capacity"] * 8
    assert stats["added_routes"] == stats["kept_routes"] - stats["original_topk_kept_routes"]
    json.dumps(stats, allow_nan=False)


def test_empty_tokens_supported():
    plan = build_plan(torch.empty(0, 8), 2)
    assert plan.weights.shape == (0, 8)
    assert summarize_plan(plan)["kept_routes"] == 0


@pytest.mark.parametrize("kwargs", [
    {"method": "reroute"}, {"normalization": "post"}, {"capacity_factor": -1},
    {"capacity_factor": float("nan")}, {"top_k": 0}, {"local_experts": [8], "method": "ed"},
])
def test_invalid_policy_rejected(kwargs):
    parameters = {"top_k": 2, **kwargs}
    with pytest.raises(ValueError):
        build_plan(torch.randn(8, 8), **parameters)
