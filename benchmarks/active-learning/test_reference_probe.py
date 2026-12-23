"""Rectangular distances support exact greedy gains on the chosen references."""
import unittest

import numpy as np

from facility_continuation import marginal_batch
from facility_lazy import lazy_batch


class RectangularCoverageTest(unittest.TestCase):
    def test_lazy_matches_full_scan_on_rectangular_objective(self):
        rng = np.random.default_rng(12)
        for n in (6, 31, 80):
            for m in (1, 4, n):
                for _ in range(4):
                    # Integer ties and repeated distances are deliberate.
                    d = rng.integers(0, 7, size=(n,m)).astype(float)
                    remain = np.arange(2,n)
                    expected = marginal_batch(d,remain,4)
                    actual, _ = lazy_batch(d,remain,4)
                    np.testing.assert_array_equal(expected, actual)
