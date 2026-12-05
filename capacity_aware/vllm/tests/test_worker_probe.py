"""Check the actual-assignment replay metric on CPU, including logical-source boundaries."""
import unittest
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vllm_global_drop.worker_probe import _route_counts


class ReplayCountsTest(unittest.TestCase):
    def test_ties_remote_and_invalid_padding(self):
        # Nine tokens across four sources. Source 1 owns rows 3 and 4.
        logits = torch.arange(16).float().repeat(9, 1)
        logits[1].zero_()  # The cutoff ties every expert here.
        ids = torch.full((4, 5), 9, dtype=torch.int32)  # padding outside valid bounds
        ids[0] = torch.tensor([0, 1, 3, 4, 5])
        valid = torch.zeros_like(ids, dtype=torch.bool)
        valid[0] = True
        counts = _route_counts(logits, ids, valid, first_expert=4, world_size=4)
        self.assertEqual(counts.tolist(), [5, 1, 4, 2])


if __name__ == "__main__":
    unittest.main()
