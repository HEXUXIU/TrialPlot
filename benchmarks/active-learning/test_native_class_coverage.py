from fractions import Fraction
from itertools import combinations
from math import comb
import unittest

from native_class_coverage import random_full_coverage


class CoverageTest(unittest.TestCase):
    def test_exact_formula_matches_exhaustive_subsets_including_equal_groups(self):
        for labels in ("aabbc", "aabbcc", "aaa", "abbbbb"):
            counts = [labels.count(tag) for tag in sorted(set(labels))]
            for budget in range(1, len(labels) + 1):
                hit = sum(len(set(selection)) == len(counts)
                          for selection in combinations(labels, budget))
                self.assertEqual(random_full_coverage(counts, budget),
                                 Fraction(hit, comb(len(labels), budget)))
