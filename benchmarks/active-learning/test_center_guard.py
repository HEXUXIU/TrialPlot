import unittest
import numpy as np
from threadpoolctl import threadpool_limits

from center_guard_timing import original
from native_first_batch_centers import enough_distinct, _centers


class CenterGuardTest(unittest.TestCase):
    def test_duplicate_and_signed_zero_prefixes(self):
        rng = np.random.default_rng(83)
        checked = 0
        for n in (1, 3, 20, 100):
            for d in (1, 3, 8):
                for cardinality in (1, 3, 9, 100):
                    base = rng.integers(-2, 3, size=(cardinality, d)).astype(float)
                    x = base[rng.integers(0, cardinality, size=n)]
                    x[(x == 0) & (rng.random(x.shape) > .5)] = -0.0
                    for view in (x, x[::-1], x[:, ::-1], x.astype(np.float32), x.astype(int)):
                        for b in (1, 2, 4, 8, 20):
                            self.assertEqual(enough_distinct(view, b), original(view, b))
                            checked += 1
        self.assertEqual(checked, 1200)

    def test_bad_prefix_cannot_reject_good_tail(self):
        x = np.r_[np.zeros(50), np.arange(1, 30)][:, None]
        self.assertTrue(enough_distinct(x, 20))
        self.assertFalse(enough_distinct(x, 31))
        self.assertTrue(enough_distinct(np.array([[0.], [-0.], [1.]]), 2))
        self.assertFalse(enough_distinct(np.array([[0.], [-0.], [1.]]), 3))

    def test_same_selection_and_failure(self):
        rng = np.random.default_rng(23)
        with threadpool_limits(limits=1):
            for x in (rng.normal(size=(150, 5)), np.repeat(rng.normal(size=(40, 3)), 10, axis=0)):
                for seed in range(3):
                    for budget in (10, 20, 40):
                        np.testing.assert_array_equal(_centers(x,budget,seed,original),
                                                      _centers(x,budget,seed,enough_distinct))
            for guard in (original, enough_distinct):
                for x in (np.zeros((100, 2)), np.full((100, 2), np.nan)):
                    with self.assertRaises(ValueError):
                        _centers(x, 20, 1, guard)


if __name__ == "__main__":
    unittest.main()
