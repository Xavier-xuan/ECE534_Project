import importlib.util
import math
import unittest

import torch

from vllm_global_drop.routing import plan_routes


def dense_oracle(logits, k, world, gamma, local_ed):
    """Independent dense reproduction, with the source's own experts expanded."""
    prob = logits.float().softmax(-1)
    top, topids = prob.topk(k, dim=1)
    denom = top.sum(1)
    e = logits.shape[1]
    wanted = torch.zeros_like(prob).scatter_(1, topids, 1).bool()
    result = torch.zeros_like(prob)
    owned = e // world
    for s, rows in enumerate(torch.tensor_split(torch.arange(len(logits)), world)):
        if not len(rows):
            continue
        candidates = wanted[rows].clone()
        candidates[:, s * owned:(s + 1) * owned] = True
        if not local_ed:
            candidates.fill_(True)
        cap = min(len(rows), math.floor(gamma * len(rows) * k / e))
        vals, winner = prob[rows].masked_fill(~candidates, -torch.inf).topk(cap, dim=0)
        for col in range(e):
            selected = rows[winner[vals[:, col].isfinite(), col]]
            result[selected, col] = prob[selected, col] / denom[selected]
    return result


class TestRouting(unittest.TestCase):
    def test_token_drop_never_expands_and_keeps_highest_scoring_originals(self):
        x = torch.randn(103, 16, generator=torch.Generator().manual_seed(73))
        p = x.softmax(-1)
        scores, original = p.topk(2)
        for owner in range(4):
            ids, ws, valid = plan_routes(x, first_expert=4*owner, local_experts=4,
                                         world_size=4, k=2, method="td", gamma=1.)
            for local in range(4):
                expert = 4*owner + local
                expected = []
                for batch in torch.tensor_split(torch.arange(len(x)), 4):
                    candidates = batch[(original[batch] == expert).any(dim=1)]
                    capacity = len(batch)*2//16
                    order = p[candidates, expert].argsort(descending=True)
                    expected.extend(candidates[order[:capacity]].tolist())
                won = ids[local, valid[local]]
                self.assertEqual(sorted(won.tolist()), sorted(expected))
                torch.testing.assert_close(ws[local, valid[local]], p[won, expert]/scores[won].sum(1))

    def test_dense_ed_oracle(self):
        torch.manual_seed(13)
        x = torch.randn(93, 16)
        for method in ("local_ed", "global_ed"):
            expected = dense_oracle(x, 2, 4, 1.7, method == "local_ed")
            output = torch.zeros_like(expected)
            for owner in range(4):
                first = owner * 4
                ids, w, ok = plan_routes(x, first_expert=first, local_experts=4,
                                         world_size=4, k=2, method=method, gamma=1.7)
                cols = torch.arange(first, first+4)[:, None].expand_as(ids)
                self.assertTrue((w[~ok] == 0).all())
                output[ids[ok], cols[ok]] = w[ok]
            torch.testing.assert_close(output, expected)

    def test_empty_and_source_floor(self):
        for n in (0, 1, 3, 20):
            for method in ("local_ed", "global_ed", "striped_ed"):
                ids, weights, valid = plan_routes(torch.zeros(n, 128), first_expert=32,
                                                  local_experts=32, world_size=4,
                                                  method=method, gamma=1.0)
                self.assertEqual(ids.shape, (32, 0))
                self.assertEqual(ids.shape, weights.shape)
                self.assertEqual(ids.shape, valid.shape)

    def test_normalized_weight_cutoff_and_global_substitutions(self):
        x = torch.randn(197, 64, generator=torch.Generator().manual_seed(9))
        threshold = 1/16
        prob = x.softmax(-1)
        original = prob.topk(8, dim=-1).indices
        denominator = prob.gather(1, original).sum(1)
        for method in ("local_ed", "global_ed", "striped_ed"):
            args = dict(first_expert=16, local_experts=16, world_size=4,
                        method=method, gamma=1., groups=1, k=8)
            full_ids, _, full_ok = plan_routes(x, **args)
            ids, actual, ok = plan_routes(x, **args, min_weight=threshold)
            cols = torch.arange(16, 32)[:, None].expand_as(ids)
            physical_weight = prob[ids, cols] / denominator[ids]
            torch.testing.assert_close(ids, full_ids)
            torch.testing.assert_close(ok, full_ok & (physical_weight >= threshold))
            torch.testing.assert_close(actual, physical_weight.masked_fill(~ok, 0))
            self.assertTrue((full_ok & ~ok).any())
            added = (original[ids] != cols[:, :, None]).all(dim=-1)
            self.assertTrue((ok & added).any())
            if method != "striped_ed":
                dense = dense_oracle(x, 8, 4, 1., method == "local_ed")[:, 16:32]
                expected = dense.masked_fill(dense < threshold, 0)
                scattered = torch.zeros_like(expected)
                scattered[ids[ok], cols[ok]-16] = actual[ok]
                torch.testing.assert_close(scattered, expected)

    def test_threshold_boundaries(self):
        x = torch.zeros(32, 8)
        args = dict(first_expert=0, local_experts=8, world_size=1, k=8,
                    method="striped_ed", groups=1, gamma=1.)
        for bad in (-0.001, 1.001, math.nan, math.inf):
            with self.assertRaisesRegex(ValueError, "min_weight"):
                plan_routes(x, **args, min_weight=bad)
        self.assertTrue(plan_routes(x, **args, min_weight=1/8)[2].all())
        _, weight, ok = plan_routes(x, **args, min_weight=1)
        self.assertFalse(ok.any())
        self.assertFalse(weight.any())

    def test_striped_slot_membership_and_weights(self):
        torch.manual_seed(29)
        x = torch.randn(265, 32)
        prob = x.softmax(-1)
        denom = prob.topk(4).values.sum(1)
        for gamma, groups in ((1,4), (2.5,4), (1.5,1)):
            for rank in range(4):
                ids, w, valid = plan_routes(x, first_expert=rank * 8, local_experts=8,
                                            world_size=4, method="striped_ed", gamma=gamma,
                                            k=4, groups=groups, layer_id=3)
                self.assertTrue(valid.all())
                slot_offset = 0
                for s, source_rows in enumerate(torch.tensor_split(torch.arange(265), 4)):
                    c = int(gamma * len(source_rows) * 4 / 32)
                    g = groups if len(source_rows) >= c * groups else 1
                    for e in range(8):
                        residue = (e // (8 // g) + 3 + s) % g
                        pool = source_rows[residue::g]
                        for b in range(c):
                            nth = pool[(b*len(pool))//c:((b+1)*len(pool))//c]
                            best = nth[prob[nth, rank*8+e].argmax()]
                            self.assertEqual(ids[e, slot_offset+b].item(), best.item())
                    slot_offset += c
                self.assertEqual(ids.shape[1], slot_offset)
                expected = prob[ids, torch.arange(rank*8, rank*8+8)[:, None]] / denom[ids]
                torch.testing.assert_close(w, expected)

    @unittest.skipUnless(torch.cuda.is_available() and importlib.util.find_spec("triton"),
                         "Triton/CUDA not installed")
    def test_triton_matches_reference(self):
        torch.manual_seed(2)
        for n, experts, groups, k, gamma, tied in (
                (1769, 128, 4, 8, 1., False),
                (412, 128, 4, 8, 0.5, True),
                (403, 48, 3, 4, 1., False),
                (601, 128, 1, 8, 1.25, False),
                (99, 32, 4, 8, 2., False)):
            x = torch.randn(n, experts, device="cuda", dtype=torch.bfloat16)
            if tied:
                x.zero_()
            args = dict(first_expert=experts//4, local_experts=experts//4,
                        world_size=4, method="striped_ed", gamma=gamma,
                        k=k, groups=groups, layer_id=9)
            ref = plan_routes(x, **args, striped_kernel="torch")
            out = plan_routes(x, **args, striped_kernel="triton")
            for expected, actual in zip(ref, out):
                torch.testing.assert_close(actual, expected)


if __name__ == "__main__":
    unittest.main()
