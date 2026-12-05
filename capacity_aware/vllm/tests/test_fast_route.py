import importlib.util
import unittest

import torch

from vllm_global_drop.fast_route import route_fast


def oracle(logits, first, local, world, gamma, threshold):
    # Independent dense gather; one argmax for each contiguous window.
    p = logits.float().softmax(-1)
    normalized = p / p.topk(8).values.sum(1, keepdim=True)
    parts = torch.tensor_split(torch.arange(len(p), device=p.device), world)
    selected = []
    for part in parts:
        count = min(len(part), int(gamma * len(part) * 8 / 128))
        for slot in range(count):
            window = part[slot * len(part) // count:(slot + 1) * len(part) // count]
            local_index = p.index_select(0, window)[:, first:first+local].argmax(0)
            selected.append(window[local_index])
    if not selected:
        ids = torch.empty((local, 0), dtype=torch.long, device=p.device)
    else:
        ids = torch.stack(selected, 1)
    vals = normalized[ids, torch.arange(first, first+local, device=p.device)[:, None]]
    valid = vals >= threshold
    return ids, vals.masked_fill(~valid, 0.), valid


class FastRouteTest(unittest.TestCase):
    def exercise(self, device):
        for n, gamma, threshold, base, tied in (
                (123, 1., .0625, 96, False), (127, 1., .0625, 32, True),
                (63, 1., 0., 0, False), (7, 1., .0625, 64, False),
                (256, .5, .125, 32, True), (0, 1., .5, 64, False),
                (517, 1., .0625, 64, False)):
            gen = torch.Generator().manual_seed(n)
            # Exercise noncontiguous column strides.
            x = torch.randn(n, 256, generator=gen)[:, ::2].to(device)
            if tied:
                x.zero_()
            params = dict(first_expert=base, local_experts=32, world_size=4,
                          gamma=gamma, min_weight=threshold)
            actual = route_fast(x, **params)
            ref = oracle(x, base, 32, 4, gamma, threshold)
            for a, b in zip(actual, ref):
                torch.testing.assert_close(a, b, rtol=2e-5, atol=1e-7)

    def test_cpu(self):
        self.exercise("cpu")

    @unittest.skipUnless(torch.cuda.is_available() and importlib.util.find_spec("triton"),
                         "requires CUDA and Triton")
    def test_real_kernel(self):
        self.exercise("cuda")


if __name__ == "__main__":
    unittest.main()
