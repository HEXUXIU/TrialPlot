import unittest
import numpy as np
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from first_batch_timing import select, POLICIES
from native_first_batch_fit import orders
from native_first_batch_centers import centers


class TimingTests(unittest.TestCase):
    def test_standalone_choices_match_previous_protocol(self):
        x = np.random.default_rng(42).normal(size=(89, 7))
        scaled = StandardScaler().fit_transform(x)
        with threadpool_limits(limits=1):
            for seed in (501, 502):
                for budget in (10, 20, 40):
                    expected = [s[:budget] for s in orders(x, scaled, seed)]
                    expected.append(centers(scaled, budget, seed))
                    for policy, choice in zip(POLICIES, expected):
                        np.testing.assert_array_equal(select(x, budget, seed, policy), choice)


if __name__ == "__main__":
    unittest.main()
