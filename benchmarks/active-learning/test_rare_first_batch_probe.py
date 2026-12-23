import unittest
import numpy as np

from rare_first_batch_probe import data, uniform_hit_probability


class RareFirstBatchTests(unittest.TestCase):
    def test_pool_and_eval_counts(self):
        x, y, tx, ty = data(10, "hidden")
        self.assertEqual(np.bincount(y).tolist(), [1000, 1000, 10])
        self.assertEqual(np.bincount(ty).tolist(), [200, 200, 200])
        self.assertEqual(len(np.unique(np.vstack([x, tx]), axis=0)), 2610)
        np.testing.assert_array_equal(x, data(10, "hidden")[0])

    def test_uniform_probability(self):
        self.assertAlmostEqual(uniform_hit_probability(10, 1, 3), .3)
        self.assertEqual(uniform_hit_probability(10, 2, 10), 1.)
        self.assertEqual(uniform_hit_probability(10, 2, 0), 0.)


if __name__ == "__main__":
    unittest.main()
