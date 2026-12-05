import math

import pytest
import torch

from capacity_qwen.routing import build_plan


@pytest.mark.parametrize("gamma", [.5, 1., 2., float("inf"), 0.])
def test_budget_refill_matches_independent_one_round_assignment(gamma):
    # Skewed gates create hot originals and competing fallback proposals.
    rng = torch.Generator().manual_seed(412)
    logits = torch.randn(40, 12, generator=rng)
    logits[:, :4] += 3
    scores = logits.softmax(dim=1)
    k = 3
    cap = math.floor(gamma * 40 * k / 12) if math.isfinite(gamma) else 40
    originals = [set(row.argsort(descending=True)[:k].tolist()) for row in scores]
    accepted = [set() for _ in originals]
    spare = []
    for e in range(12):
        requests = sorted((t for t in range(40) if e in originals[t]), key=lambda t: -scores[t,e].item())
        for t in requests[:cap]:
            accepted[t].add(e)
        spare.append(max(0, cap - len(requests)))
    proposals = []
    for t in range(40):
        available = (e for e in range(12) if spare[e] and e not in originals[t])
        best = sorted(available, key=lambda e: -scores[t,e].item())[:4]
        proposals.append(best if len(accepted[t]) < k else [])
    offers = [set() for _ in originals]
    for e in range(12):
        requests = sorted((t for t in range(40) if e in proposals[t]), key=lambda t: -scores[t,e].item())
        for t in requests[:spare[e]]:
            offers[t].add(e)
    plan = build_plan(logits, k, "ed_budget", gamma, local_experts=[0, 1, 2])
    for t in range(40):
        final = accepted[t] | set([e for e in proposals[t] if e in offers[t]][:k-len(accepted[t])])
        assert set(plan.kept_mask[t].nonzero().flatten().tolist()) == final
        assert set(plan.candidate_mask[t].nonzero().flatten().tolist()) == originals[t] | set(proposals[t])
    assert (plan.kept_mask.sum(0) <= cap).all()
    assert (plan.kept_mask.sum(1) <= k).all()
    weights = scores / scores.topk(k).values.sum(1, keepdim=True)
    torch.testing.assert_close(plan.weights, weights * plan.kept_mask)
