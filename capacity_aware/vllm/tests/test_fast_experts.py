"""Device test for compacted, gathered and scattered expert GEMMs."""
import importlib.util
import unittest

import torch
import torch.nn.functional as F


@unittest.skipUnless(torch.cuda.is_available() and importlib.util.find_spec("triton"),
                     "requires CUDA and Triton")
class TestFastExperts(unittest.TestCase):
    def test_compaction_across_execution_chunks(self):
        from vllm_global_drop.fast_experts import _pack_routes
        slots = 1251
        counts = [33, 511, 513, 897]
        order = torch.randperm(slots, device="cuda")
        valid = order[None, :] < torch.tensor(counts, device="cuda")[:, None]
        ids = torch.arange(slots, device="cuda").expand(4, -1).contiguous()
        weights = ids.float()*.0001
        packed_ids, packed_weights, lengths = _pack_routes(ids, weights, valid)
        self.assertEqual(lengths.tolist(), counts)
        for e, count in enumerate(counts):
            torch.testing.assert_close(packed_ids[e, :count].long(), ids[e, valid[e]])
            torch.testing.assert_close(packed_weights[e, :count], weights[e, valid[e]])
            active_tiles = sum((min(512, max(count-s, 0))+31)//32 for s in range(0, slots, 512))
            self.assertEqual(active_tiles, (count+31)//32)

    def test_masked_duplicate_ragged_and_empty(self):
        from vllm_global_drop.fast_experts import local_moe_fast
        generator = torch.Generator(device="cuda").manual_seed(422)
        def rand(*shape):
            return torch.randn(shape, generator=generator, device="cuda", dtype=torch.bfloat16)
        # Includes irregular non-64 projection sizes and more than one chunk.
        hidden = rand(83, 96)
        w13, w2 = rand(4, 192, 96)/10, rand(4, 96, 96)/10
        ids = torch.randint(83, (4, 127), generator=generator, device="cuda")
        weights = torch.rand(ids.shape, generator=generator, device="cuda")
        valid = torch.rand(ids.shape, generator=generator, device="cuda") > .37
        valid[0] = False
        ids[~valid] = -999
        valid[:, 61:81] = False
        ref = torch.zeros_like(hidden, dtype=torch.float32)
        for e in range(4):
            rows = ids[e][valid[e]]
            gate, up = F.linear(hidden[rows], w13[e]).float().chunk(2, dim=-1)
            activation = (F.silu(gate) * up).to(hidden.dtype)
            output = F.linear(activation, w2[e]).float()
            ref.index_add_(0, rows, output * weights[e][valid[e], None])
        actual = local_moe_fast(hidden, w13, w2, ids, weights, valid, chunk=53)
        torch.testing.assert_close(actual.float(), ref.bfloat16().float(), rtol=.035, atol=.025)
        empty = local_moe_fast(hidden, w13, w2, ids[:, :0], weights[:, :0], valid[:, :0])
        self.assertEqual(torch.count_nonzero(empty).item(), 0)
        inactive = local_moe_fast(hidden, w13, w2, ids, weights, torch.zeros_like(valid), chunk=53)
        self.assertEqual(torch.count_nonzero(inactive).item(), 0)
