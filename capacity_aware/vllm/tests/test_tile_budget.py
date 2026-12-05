import unittest

import torch

from vllm_global_drop.tile_budget import apply_tile_budget


def compact_tiles(count, chunk=512, width=32):
    """Count nonempty GEMM row tiles in the executor after global compaction."""
    return sum((min(chunk, count-start) + width - 1)//width
               for start in range(0, count, chunk))


class TileBudgetTest(unittest.TestCase):
    def test_compacted_gemm_tiles_and_weights_across_chunks(self):
        anchors = [0,1,31,32,33,511,512,513,1024,1030]
        slots = 1088
        ids = torch.arange(slots)[None].expand(len(anchors), -1)
        keep = torch.ones(ids.shape, dtype=torch.bool)
        w = torch.full(ids.shape, .07)
        # Lay anchors out across the original physical memory chunk boundaries.
        # Invalid high-weight entries must not become anchors.
        order = torch.randperm(slots, generator=torch.Generator().manual_seed(17))
        for e, count in enumerate(anchors):
            w[e,order[:count]] = .125
            keep[e,order[-5:]] = False
            w[e,order[-5:]] = 1.
        ids_out, out, ok = apply_tile_budget(ids, w, keep, slots)
        ids_base, w_base, base = apply_tile_budget(ids, w, keep, slots, anchor_only=True)
        torch.testing.assert_close(ids_out,ids)
        torch.testing.assert_close(ids_base,ids)
        torch.testing.assert_close(w_base, w.masked_fill(~base,0))
        torch.testing.assert_close(out,w.masked_fill(~ok,0))
        self.assertFalse((base & ~ok).any())
        self.assertFalse((ok & ~keep).any())
        for e, count in enumerate(anchors):
            expected = count + min((-count)%32, int((keep[e] & ~base[e]).sum()))
            self.assertEqual(int(base[e].sum()),count)
            admitted = int(ok[e].sum())
            self.assertEqual(admitted, expected)
            self.assertEqual(compact_tiles(admitted), compact_tiles(count))

    def test_priority_compensates_for_existing_anchor_coverage(self):
        # Expert 0 has 31 anchors, so it can grant just one weak route.
        # Token 60 has a stronger weak weight, but its other-expert anchor
        # discounts its priority. Token 61 has no existing anchor.
        ids = torch.arange(70)[None].repeat(2,1)
        w = torch.zeros(2,70)
        w[0,:31] = .2
        w[0,60:62] = torch.tensor([.11,.08])
        w[1,60] = .13
        valid = w > 0
        _, out, ok = apply_tile_budget(ids, w, valid, 70)
        self.assertTrue(ok[0,61])
        self.assertFalse(ok[0,60])
        self.assertTrue(ok[1,60])
        self.assertEqual(float(out[0,61]),float(w[0,61]))

    def test_empty_and_short_tables(self):
        shape = (4,0)
        ids = torch.empty(shape,dtype=torch.long)
        w = torch.empty(shape)
        valid = torch.empty(shape,dtype=torch.bool)
        for chunk in (1,32):
            _, out, ok = apply_tile_budget(ids,w,valid,0,tile_size=chunk)
            self.assertEqual(tuple(ok.shape),shape)
            self.assertEqual(out.numel(),0)
        ids = torch.arange(3)[None]
        w = torch.tensor([[.126,.10,.08]])
        valid = torch.tensor([[True,True,False]])
        for size,expected in [(1,[True,False,False]),(32,[True,True,False])]:
            _, _, ok = apply_tile_budget(ids,w,valid,3,tile_size=size)
            self.assertEqual(ok.tolist(),[expected])
        for tokens, width in [(-1,32),(3,0)]:
            with self.assertRaises(ValueError):
                apply_tile_budget(ids,w,valid,tokens,tile_size=width)


if __name__ == "__main__":
    unittest.main()
