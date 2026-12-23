from fractions import Fraction
import random
import unittest

import numpy as np

from agentic_automl.decision import decision_counts, fit_decision


class DecisionLimitsTest(unittest.TestCase):
    def test_capacity_fixture_has_one_choice_that_no_cost_can_select(self):
        bins = [(0.8, 3, 5), (0.55, 5, 2), (0.2, 2, 13)]
        scores = np.array([score for score, p, n in bins for _ in range(p + n)])
        actual = np.array([value for _, p, n in bins for value in [True] * p + [False] * n])
        counts = [decision_counts(actual, flags) for flags in (
            np.zeros_like(actual), scores >= 0.8, scores >= 0.55, scores >= 0.2,
        )]
        self.assertEqual([row["predicted_positives"] for row in counts], [0, 8, 15, 30])
        self.assertEqual([row["false_positives"] for row in counts], [0, 5, 7, 20])
        bounds = dict(validation_max_misses=7, validation_max_false_alarms=5)
        for cost in (0.1, 0.4, 1.0, 5 / 3, 3.0, 100.0):
            with self.subTest(cost=cost):
                self.assertNotEqual(fit_decision(scores, actual, 1, cost)["threshold"], 0.8)
                self.assertEqual(fit_decision(scores, actual, 1, cost, **bounds)["threshold"], 0.8)
        with self.assertRaisesRegex(ValueError, r"fewest misses 7/10.*fewest false alarms 7/20"):
            fit_decision(scores, actual, 1, 1.0, **dict(bounds, validation_max_misses=6))

    def test_one_pass_matches_exhaustive_oracle(self):
        rng = random.Random(184)
        for _ in range(320):
            scores = np.array(rng.choices([0., 0.33, 0.66, 1.], k=rng.randrange(2, 22)))
            actual = np.array(rng.choices([False, True], k=len(scores)))
            cost = rng.choice([0.0001, 0.5, 1., 1.3, 2., 1e100])
            caps = rng.choice([None, 0, 2, 6]), rng.choice([None, 0, 2, 6])
            choices, errors = [], []
            for threshold in [None, *sorted(set(scores), reverse=True)]:
                flags = np.zeros(len(scores), dtype=bool) if threshold is None else scores >= threshold
                fn, fp = int((actual & ~flags).sum()), int((~actual & flags).sum())
                errors.append((fn, fp))
                if (caps[0] is not None and fn > caps[0]) or (caps[1] is not None and fp > caps[1]):
                    continue
                choices.append((Fraction(cost) * fn + fp, int(flags.sum()), threshold))
            kwargs = dict(validation_max_misses=caps[0], validation_max_false_alarms=caps[1])
            if not choices:
                fn_min = min(fn for fn, fp in errors if fp <= caps[1])
                fp_min = min(fp for fn, fp in errors if fn <= caps[0])
                self.assertGreater(fn_min, caps[0])
                self.assertGreater(fp_min, caps[1])
                with self.assertRaisesRegex(
                    ValueError,
                    rf"fewest misses {fn_min}/{int(actual.sum())}.*"
                    rf"fewest false alarms {fp_min}/{int((~actual).sum())}",
                ):
                    fit_decision(scores, actual, 1, cost, **kwargs)
            else:
                expected = min(choices, key=lambda row: row[:2])[2]
                self.assertEqual(fit_decision(scores, actual, 1, cost, **kwargs)["threshold"], expected)

    def test_rejects_invalid_limits(self):
        for bad in (True, -1, 1.0, "2"):
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, "nonnegative integers"):
                fit_decision(np.array([0.3]), np.array([True]), 1, 1.0,
                             validation_max_false_alarms=bad)
