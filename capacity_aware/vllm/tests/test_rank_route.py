import importlib.util
import unittest

import torch

from vllm_global_drop.rank_route import route_rank


class RankRouteTest(unittest.TestCase):
    def test_nomination_is_global_and_work_is_bounded(self):
        # Expert 32 is absent from the global top-8, but is still the first
        # nominee on its GPU. Positive weight and tau=0 let its route survive.
        vals = torch.arange(128, 0, -1).float()/32
        x = vals.repeat(259, 1)
        token_calls = torch.zeros(len(x), dtype=torch.long)
        for owner in range(4):
            ids, weights, ok = route_rank(x, first_expert=32*owner, local_experts=32,
                                          world_size=4, gamma=1, min_weight=0, nominations=2)
            self.assertTrue(ok[:2].all())
            self.assertFalse(ok[2:].any())
            self.assertTrue((weights[~ok] == 0).all())
            self.assertTrue((weights[ok] > 0).all())
            token_calls += torch.bincount(ids[ok], minlength=len(x))
        self.assertEqual(int(token_calls.max()),8)
        # With all logits tied, each destination selects its least-index
        # two experts. Earliest token in each tied window wins.
        ids, weights, ok = route_rank(torch.zeros_like(x), first_expert=96,
                                      local_experts=32, world_size=4, gamma=1.,
                                      min_weight=.125, nominations=1)
        self.assertTrue(ok[0].all())
        self.assertFalse(ok[1:].any())
        self.assertEqual(float(weights[0,0]), .125)
        self.assertEqual(int(ids[0,0]), 0)

    @unittest.skipUnless(torch.cuda.is_available() and importlib.util.find_spec("triton"),
                         "requires CUDA and Triton")
    def test_fused_cuda_matches_cpu_oracle(self):
        for n, gamma, m, threshold, ties in (
                (63,1,1,0,False), (317, .5, 1,.0625,False), (553,1,2,.0625,False),
                (263,1,2,.125,True), (4,.5,1,.0625,False)):
            x = torch.randn(n,128,generator=torch.Generator().manual_seed(n)).bfloat16()
            if ties:
                x.zero_()
            kwargs = dict(first_expert=64, local_experts=32, world_size=4, gamma=gamma,
                          min_weight=threshold, nominations=m)
            expected = route_rank(x, **kwargs)
            actual = route_rank(x.cuda(), **kwargs)
            for a, e in zip(actual, expected):
                torch.testing.assert_close(a.cpu(),e,rtol=2e-5,atol=1e-7)


if __name__ == "__main__":
    unittest.main()
