import pytest
import torch

from capacity_qwen.routing import build_plan


@pytest.mark.parametrize("normalization", ["paper", "qwen"])
def test_global_ed_opens_remote_expert_and_uses_original_weight_rule(normalization):
    # Expert 3 is remote and never an original top-1. Source cap is one.
    logits = torch.tensor([[4., 0., -1., -2.], [3., 0., -1., 2.],
                           [0., 4., -1., -2.], [0., -1., 4., -2.]])
    local = build_plan(logits, 1, "ed", 1., normalization, local_experts=[0])
    plan = build_plan(logits, 1, "ed_global", 1., normalization, local_experts=[0])
    assert local.capacity == plan.capacity == 1
    assert not local.kept_mask[:, 3].any()
    assert plan.candidate_mask.all()
    assert torch.equal(plan.original_mask, local.original_mask)
    scores = logits.softmax(dim=1)
    winners = scores.argmax(dim=0)
    mask = torch.zeros_like(scores, dtype=torch.bool)
    mask[winners, torch.arange(4)] = True
    assert mask[1, 3] and torch.equal(mask, plan.kept_mask)
    weights = scores / scores.amax(dim=1, keepdim=True) if normalization == "qwen" else scores
    torch.testing.assert_close(plan.weights, weights * mask)
