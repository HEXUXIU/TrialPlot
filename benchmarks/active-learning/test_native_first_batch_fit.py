import json
from pathlib import Path
import unittest

import numpy as np
from sklearn.datasets import load_digits, load_wine
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from native_first_batch_fit import BUDGETS, fit_one, orders


class NativeFirstBatchFitTest(unittest.TestCase):
    def test_orders_reproduce_the_previously_recorded_coverage(self):
        old = json.loads(Path(__file__).with_name("native-class-coverage.json").read_text())
        for name, load in (("digits", load_digits), ("wine", load_wine)):
            x, y = load(return_X_y=True)
            pool, _ = train_test_split(np.arange(len(y)), test_size=.25,
                                       stratify=y, random_state=43)
            raw, labels = x[pool], y[pool]
            scaled = StandardScaler().fit_transform(raw)
            for seed, *expected in old["datasets"][name]["records"][:32]:
                got = [len(set(labels[sel[:b]])) for sel in orders(raw, scaled, seed) for b in BUDGETS]
                self.assertEqual(got, [expected[i] for i, col in enumerate(old["columns"][1:])
                                       if int(col.rsplit("_", 1)[-1]) in BUDGETS])

    def test_one_seen_class_is_an_explicit_prediction_not_a_dropped_run(self):
        x = np.array([[0.], [1.], [2.]])
        y = np.array([7, 7, 8])
        np.testing.assert_array_equal(fit_one(x, y, np.array([0, 1]), x), [7, 7, 7])
