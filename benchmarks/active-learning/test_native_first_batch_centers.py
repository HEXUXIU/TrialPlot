import unittest

import numpy as np
from threadpoolctl import threadpool_limits

from native_first_batch_centers import centers


class CentersTest(unittest.TestCase):
    def test_uses_real_members_near_each_center_and_repeats(self):
        # Two distinct groups of three; the centers themselves are real rows.
        x = np.array([[-9.], [-10.], [-11.], [9.], [10.], [11.]])
        with threadpool_limits(limits=1):
            for seed in range(10):
                first = centers(x, 2, seed)
                self.assertEqual(set(first), {1, 4})
                self.assertEqual(first.tolist(), centers(x, 2, seed).tolist())

    def test_refuses_impossible_budget_instead_of_silently_buying_less(self):
        x = np.array([[2.], [2.], [3.]])
        for budget in (0, 3, 4):
            with self.assertRaises(ValueError):
                centers(x, budget, 1)

    def test_known_distinct_samples_exact_budget(self):
        x = np.array([[1., 2.], [1., 2.], [2., 1.]])
        with threadpool_limits(limits=1):
            picks = centers(x, 2, 42)
        self.assertEqual(len(set(picks)), 2)
        self.assertEqual(len(np.unique(x[picks], axis=0)), 2)
