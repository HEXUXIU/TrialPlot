import unittest

import numpy as np

from rule_or_model_probe import opening_rule, route_rule, sample


class RuleOrModelTest(unittest.TestCase):
    def test_strict_sixty_boundary_and_orientation(self):
        boxes = np.array([[59, 30, 25, 0], [60, 25, 30, 1],
                          [61, 30, 25, 0], [58, 30, 26, 0],
                          [25, 31, 55, 0]])
        np.testing.assert_array_equal(route_rule(boxes), [False, False, True, False, False])
        np.testing.assert_array_equal(opening_rule(boxes), [False, False, False, True, True])

    def test_labels_are_distinct_and_sampling_is_reproducible(self):
        x, labels = sample(3, 1600)
        replay, again = sample(3, 1600)
        np.testing.assert_array_equal(x, replay)
        for k in labels:
            np.testing.assert_array_equal(labels[k], again[k])
            self.assertEqual(set(labels[k]), {False, True})
        self.assertTrue(np.any(labels["policy_route"] != labels["observed_jam"]))


if __name__ == "__main__":
    unittest.main()
