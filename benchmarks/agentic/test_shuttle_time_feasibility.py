from collections import Counter
import random
import unittest

from shuttle_time_feasibility import ordered_cut_support


class TimeFeasibility(unittest.TestCase):
    def test_one_time_class_cannot_cross_any_boundary(self):
        result = ordered_cut_support([(0, 1), (0, 2), (1, 1), (1, 1), (2, 1)])
        self.assertEqual(result["cuts_with_all_classes_on_both_sides"], 0)
        self.assertEqual(result["number_of_time_values_per_class"], {1: 3, 2: 1})
        self.assertEqual(result["candidate_cuts"], 2)

    def test_prefix_matches_brute_force_and_is_order_independent(self):
        rng = random.Random(941)
        for _ in range(100):
            rows = [(rng.randrange(9), rng.randrange(5)) for _ in range(45)]
            times = sorted({t for t, _ in rows})
            labels = {k for _, k in rows}
            ref = Counter(len({k for t, k in rows if t <= split} &
                              {k for t, k in rows if t > split}) for split in times[:-1])
            before = ordered_cut_support(rows)
            self.assertEqual(before["shared_class_count_histogram"], ref)
            self.assertEqual(before["cuts_with_all_classes_on_both_sides"], ref[len(labels)])
            rng.shuffle(rows)
            self.assertEqual(ordered_cut_support(rows), before)

    def test_rejects_degenerate_data(self):
        for rows in ([], [(0, 1), (0, 2)], [(0, 1), (1, 1)]):
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                ordered_cut_support(rows)
