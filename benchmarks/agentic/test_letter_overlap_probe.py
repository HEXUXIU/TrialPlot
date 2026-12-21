import unittest
from collections import Counter

import numpy as np

from letter_overlap_probe import metrics, split_controls


class LetterOverlapProbeTest(unittest.TestCase):
    def test_matched_removal_preserves_histogram_and_removes_all_twins(self):
        x = np.asarray([[1], [1], [2], [3], [4], [5], [6], [1], [6], [8]])
        y = np.asarray(["A", "A", "A", "A", "A", "B", "B", "A", "B", "B"])
        clean, matched, seen = split_controls(x, y, 7, np.random.default_rng(112))
        self.assertEqual(set(clean), {2, 3, 4, 5})
        self.assertTrue({0, 1, 6} <= set(matched))
        self.assertEqual(len(clean), len(matched))
        self.assertEqual(Counter(y[clean]), Counter(y[matched]))
        self.assertEqual(seen.tolist(), [True, True, False])
        self.assertFalse(set(map(tuple, x[clean])) & set(map(tuple, x[7:])))

    def test_balanced_and_raw_accuracy_are_distinct(self):
        result = metrics(["A", "A", "A", "B"], ["A", "A", "A", "A"])
        self.assertEqual(result, {"examples": 4, "correct": 3, "balanced_accuracy": .5})
