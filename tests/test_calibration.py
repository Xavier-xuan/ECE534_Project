import unittest

import numpy as np

from cwh_v4.calibration import Batch, fit_layer, linear_owners
from fit_native_policy import native_replay


def native_step(hot=0):
    ids = np.tile([hot, 1, 2, 32, 33, 64, 65, 96], (64, 1))
    weights = np.tile([.27, .16, .14, .12, .10, .09, .08, .04], (64, 1))
    ids[0, -1] = 127
    weights[0, -1] = .001
    return [Batch(ids, weights, call=7)]


class CalibrationTests(unittest.TestCase):
    def test_reselects_on_native_load_and_gates_holdout(self):
        train = [native_step()]
        result = fit_layer(5, train, [native_step()], linear_owners(4), native_replay)
        self.assertTrue(result["enabled"], result)
        self.assertEqual(result["cold"], 127)
        self.assertEqual(linear_owners(4)[result["hot"]], 0)
        self.assertGreater(result["replica_fraction"], 0)
        before, after = result["calibration"]["holdout_peak"]
        self.assertLess(after, before)
        self.assertEqual(*result["calibration"]["holdout_kept"])
        balanced = native_step()
        balanced[0].ids[:, 1] = 97
        changed = fit_layer(5, train, [balanced], linear_owners(4), native_replay)
        self.assertFalse(changed["enabled"])


if __name__ == "__main__":
    unittest.main()
