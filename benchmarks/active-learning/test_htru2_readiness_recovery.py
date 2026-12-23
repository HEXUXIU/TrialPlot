import unittest
from unittest.mock import patch

import numpy as np

from htru2_readiness_recovery import select_batches


class ReadinessRecoveryTest(unittest.TestCase):
    def setUp(self):
        self.x = np.arange(120, dtype=float).reshape(60, 2)
        self.old = np.array([0, 1, 2, 20, 21, 22])
        self.available = np.array([i for i in range(60) if i not in self.old])

    def test_target_ranking_has_unique_new_records_and_repeats(self):
        y = np.array([0, 0, 0, 1, 1, 1])
        a, fallback = select_batches(self.x, self.old, y, self.available, 4, 17)
        b, _ = select_batches(self.x, self.old, y, self.available, 4, 17)
        self.assertFalse(fallback)
        for chosen, repeat in zip(a, b):
            self.assertEqual(len(set(chosen)), 4)
            self.assertTrue(set(chosen) <= set(self.available))
            np.testing.assert_array_equal(chosen, repeat)
        # Larger x predicts the explicitly requested positive class.
        np.testing.assert_array_equal(a[3], [59, 58, 57, 56])

    def test_single_class_uses_explicit_uniform_fallback(self):
        with patch("htru2_readiness_recovery.make_pipeline", side_effect=AssertionError("fit")):
            choices, fallback = select_batches(self.x, self.old, np.zeros(6), self.available, 4, 17)
        self.assertTrue(fallback)
        for i in (0, 2, 3, 4):
            np.testing.assert_array_equal(choices[i], self.available[:4])

    def test_invalid_index_sets_and_budget_refuse(self):
        for known, y, avail, budget in (
            (self.old, [0], self.available, 4),
            (self.old, np.zeros(6), np.r_[self.available, self.old[0]], 4),
            (self.old, np.zeros(6), self.available, len(self.available) + 1),
        ):
            with self.assertRaises(ValueError):
                select_batches(self.x, known, y, avail, budget, 17)
