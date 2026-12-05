import importlib.util
import unittest

import torch

from vllm_global_drop.rank_route import route_rank


def run(logits, *, local, first=32, gamma=1, tau=0, m=1):
    return route_rank(logits, first_expert=first, local_experts=32, world_size=4,
                      gamma=gamma, min_weight=tau, nominations=m, local_only=local)


class LocalRankControlTest(unittest.TestCase):
    def test_eighth_place_tie_and_source_boundaries(self):
        # Seven higher experts, then two tied candidates in the target shard.
        logits = torch.zeros(131, 128)
        logits[:, :7] = 2
        logits[:, 32:34] = 1
        global_ids, global_weights, global_ok = run(logits, local=False, m=2, gamma=16)
        ids, weights, ok = run(logits, local=True, m=2, gamma=16)
        self.assertTrue(global_ok[:2].all())
        self.assertFalse(global_ok[2:].any())
        self.assertTrue(ok[0].all())  # Expert 32 takes eighth place.
        # tensor_split(131, 4) yields 33, 33, 33, 32. Expert 33 may expand
        # only on destination rank 1's own source rows.
        expected = (torch.arange(131) >= 33) & (torch.arange(131) < 66)
        self.assertTrue(torch.equal(ok[1], expected))
        self.assertFalse(ok[2:].any())
        torch.testing.assert_close(ids[ok], global_ids[ok])
        torch.testing.assert_close(weights[ok], global_weights[ok])
        self.assertTrue((weights[~ok] == 0).all())

    def test_filter_before_window_and_apply_same_threshold(self):
        logits = torch.zeros(256, 128)
        logits[:, 33] = 2
        logits[0, :] = -8
        logits[0, :8] = 5.1
        logits[0, 32] = 5  # High full-softmax probability, but rank 9.
        logits[1].zero_()
        logits[1, 32] = .01  # Low full-softmax probability, but rank 1.
        ids, _, ok = run(logits, local=False)
        self.assertTrue(ok[0, 0])
        self.assertEqual(int(ids[0, 0]), 0)
        ids, weights, ok = run(logits, local=True)
        self.assertTrue(ok[0, 0])
        self.assertEqual(int(ids[0, 0]), 1)
        self.assertGreater(float(weights[0, 0]), .125)
        _, weights, ok = run(logits, local=True, tau=.2)
        self.assertFalse(ok[0, 0])
        self.assertEqual(float(weights[0, 0]), 0.)

    @unittest.skipUnless(torch.cuda.is_available() and importlib.util.find_spec("triton"),
                         "requires CUDA and Triton")
    def test_cuda_matches_torch_and_preserves_default_global(self):
        seeded = torch.Generator().manual_seed(843)
        for n, gamma, tau, m, tied in [(317, .5, .0625, 1, False), (263, 1, .125, 2, True),
                                       (153, 2, 0, 2, False), (4, .5, .0625, 1, False)]:
            z = torch.randn(n, 128, generator=seeded).bfloat16()
            if tied:
                z.zero_()
            z_gpu = z.cuda()
            for first in (0, 32, 64, 96):
                cfg = dict(first=first, gamma=gamma, tau=tau, m=m)
                for local in (False, True):
                    with self.subTest(n=n, first=first, local=local):
                        oracle = run(z, local=local, **cfg)
                        actual = run(z_gpu, local=local, **cfg)
                        for observed, expected in zip(actual, oracle):
                            torch.testing.assert_close(observed.cpu(), expected, rtol=2e-5, atol=1e-7)
                implicit = route_rank(z_gpu, first_expert=first, local_experts=32, world_size=4,
                                      gamma=gamma, min_weight=tau, nominations=m)
                for default, explicit in zip(implicit, run(z_gpu, local=False, **cfg)):
                    self.assertTrue(torch.equal(default, explicit))


if __name__ == "__main__":
    unittest.main()
