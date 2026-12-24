import unittest

import numpy as np
from threadpoolctl import threadpool_limits

from gradient_logdet_dev import fit
from pendigits_gradient_dev import original_choice
from pendigits_gradient_factorial import METHODS, select


class FactorialTest(unittest.TestCase):
    def test_original_controls_match(self):
        rng = np.random.default_rng(919)
        x = rng.normal(size=(130, 8))
        y = np.arange(len(x)) % 3
        with threadpool_limits(limits=1):
            model = fit(x[:40], y[:40], 5)
            for old, new in (("gradient_spread", "spread_4"),
                             ("gradient_badge", "badge_full")):
                a, ca = original_choice(old, model, x[40:], 8,
                                        np.random.default_rng(234))
                b, cb = select(new, model, x[40:], 8,
                               np.random.default_rng(234))
                np.testing.assert_array_equal(a, b)
                self.assertEqual(ca, cb)

    def test_candidate_cost_and_distinctness(self):
        rng = np.random.default_rng(112)
        x = rng.normal(size=(300, 3))
        y = np.arange(300) % 3
        with threadpool_limits(limits=1):
            model = fit(x[:40], y[:40], 5)
            for method in METHODS:
                picks, cost = select(method, model, x[40:], 10,
                                     np.random.default_rng(18))
                self.assertEqual(len(set(picks)), 10)
                cap = method.split("_")[1]
                self.assertEqual(cost, 9*(260 if cap == "full" else int(cap)*10))
                self.assertTrue(np.all((picks >= 0) & (picks < 260)))

    def test_fallback_same_for_every_method(self):
        x = np.zeros((30, 3))
        results = [select(m, None, x, 5, np.random.default_rng(6)) for m in METHODS]
        for ids, cost in results:
            np.testing.assert_array_equal(ids, results[0][0])
            self.assertEqual(cost, 0)
