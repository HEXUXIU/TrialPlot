import unittest
from unittest.mock import patch

import numpy as np
from htru2_gated_recovery import acquire, MIN_DISTINCT_PER_CLASS


class GatedRecoveryTest(unittest.TestCase):
    def setUp(self):
        self.raw = np.arange(80, dtype=float).reshape(40, 2)
        self.old = np.arange(12)
        self.y = np.array([0] * 5 + [1] * 7)
        self.available = np.arange(12, 40)

    def test_switch_after_observed_positive_only(self):
        calls = []
        def ask(i):
            calls.append(i)
            return int(len(calls) == 2)
        chosen, responses, target, fits, fallback = acquire(
            self.raw, self.old, self.y, self.available, 5, "target_then_uncertainty", ask)
        self.assertEqual((target, fits, fallback), (2, 5, 0))
        self.assertEqual(calls, chosen)
        self.assertEqual(len(set(chosen)), 5)
        self.assertTrue(set(chosen) <= set(self.available))
        self.assertEqual(sum(responses) + self.y.sum(), MIN_DISTINCT_PER_CLASS)
        expected, *_ = acquire(self.raw, self.old, self.y, self.available, 2,
                               "sequential_target", lambda i: 0)
        self.assertEqual(chosen[:2], expected)

    def test_no_extra_requests_for_unfilled_deficit(self):
        calls = []
        result = acquire(self.raw, self.old, self.y, self.available, 3,
                         "target_then_uncertainty", lambda i: calls.append(i) or 0)
        self.assertEqual((len(calls), result[2], result[3]), (3, 3, 3))

    def test_single_class_explicit_fallback_and_fixed_cost(self):
        with patch("htru2_gated_recovery.make_pipeline", side_effect=AssertionError("fit")):
            result = acquire(self.raw, self.old, np.zeros(12), self.available, 3,
                             "fixed_target", lambda i: 1)
        self.assertEqual(result, ([12,13,14], [1,1,1], 3,0,1))
        result = acquire(self.raw, self.old, self.y, self.available, 3,
                         "fixed_uncertainty", lambda i: 0)
        self.assertEqual(result[2:], (0,1,0))

    def test_invalid_inputs_before_answer_callback(self):
        for known, y, remaining, budget, policy in (
            (self.old, [0], self.available, 3, "fixed_target"),
            (self.old, self.y, np.r_[self.available, 0], 3, "fixed_target"),
            (self.old, self.y, self.available, 29, "fixed_target"),
            (self.old, self.y, self.available, 3, "unknown"),
        ):
            with self.assertRaises(ValueError):
                acquire(self.raw, known, y, remaining, budget, policy,
                        lambda i: self.fail("unexpected request"))
