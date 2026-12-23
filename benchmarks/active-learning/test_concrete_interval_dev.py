import unittest

import numpy as np

from concrete_interval_dev import counts, group_maxima, partitions, upper_order_statistic


class IntervalTest(unittest.TestCase):
    def test_finite_sample_rank_and_ties(self):
        self.assertIsNone(upper_order_statistic(range(8), 9, 10))
        self.assertEqual(upper_order_statistic(range(9), 9, 10), 8)
        self.assertEqual(upper_order_statistic(range(10), 9, 10), 9)
        self.assertEqual(upper_order_statistic([1, 5, 1, 2], 2, 5), 1)
        self.assertIsNone(upper_order_statistic(range(18), 19, 20))
        self.assertEqual(upper_order_statistic(range(19), 19, 20), 18)

    def test_rank_exhaustively_on_small_distinct_permutations(self):
        from fractions import Fraction
        for n in range(1, 30):
            for num, den in ((1, 2), (9, 10), (19, 20)):
                included = 0
                for held_out in range(n+1):
                    cal = [i for i in range(n+1) if i != held_out]
                    q = upper_order_statistic(cal, num, den)
                    included += q is None or held_out <= q
                self.assertGreaterEqual(Fraction(included, n+1), Fraction(num, den))

    def test_group_max_not_mean_or_record_weighted(self):
        self.assertEqual(group_maxima([1, 2, 100, 5], [4, 4, 4, 7]).tolist(), [100, 5])
        self.assertEqual(counts(np.array([1, 2, 100, 5]), np.array([100, 5]), 5), [5, 3, 1])

    def test_invalid_scores(self):
        for v in ([], [np.inf], [np.nan], [-1]):
            with self.assertRaises(ValueError):
                upper_order_statistic(v, 9, 10)
            with self.assertRaises(ValueError):
                group_maxima(v, np.arange(len(v)))

    def test_partition_keeps_all_repeated_records_and_visits_once(self):
        groups = np.repeat(np.arange(35), np.arange(1, 36))
        review = []
        for _, fit, cal, test in partitions(groups, 1101):
            parts = [fit, cal, test]
            self.assertEqual(len(np.concatenate(parts)), len(groups))
            for i in range(3):
                for j in range(i):
                    self.assertFalse(set(groups[parts[i]]) & set(groups[parts[j]]))
            review.extend(test)
        self.assertEqual(sorted(review), list(range(len(groups))))
