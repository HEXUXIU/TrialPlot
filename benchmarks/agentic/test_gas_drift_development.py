import unittest

import numpy as np

from gas_drift_development import CLASSES, fit_model, sample, score, row_hash


class GasDriftDevelopmentTests(unittest.TestCase):
    def setUp(self):
        self.records = [(batch, i, label) for batch in (1, 6, 7, 8)
                        for i in range(4) for label in CLASSES]

    def test_matched_budget_and_roles(self):
        for batches in ((1,), (6,), (1, 6)):
            a = sample(self.records, batches, 2, 2101)
            b = sample(self.records, batches, 2, 2101)
            self.assertEqual(a, b)
            self.assertEqual(len(a), 12)
            self.assertEqual(len(set(a)), 12)
            self.assertTrue(all(self.records[i][0] in batches for i in a))
            for label in CLASSES:
                self.assertEqual(sum(self.records[i][2] == label for i in a), 2)
            self.assertFalse(set(a) & set(sample(self.records, (7,), 2, 2201)))
            self.assertEqual(row_hash(self.records, a), row_hash(self.records, b))

    def test_insufficient_history_fails_instead_of_reducing_budget(self):
        with self.assertRaises(ValueError):
            sample(self.records, (1,), 5, 2101)

    def test_score_not_dominated_by_majority(self):
        y = np.array([1] * 100 + [2, 3, 4, 5, 6])
        p = np.ones_like(y)
        self.assertEqual(score(y, p)["balanced_accuracy"], 1 / 6)
        with self.assertRaises(ValueError):
            score(y[:100], p[:100])

    def test_scaler_is_fit_only(self):
        x = np.array([[0, 2], [1, 3], [2, 4], [3, 5]])
        for kind in ("logistic", "rbf"):
            model = fit_model(kind).fit(x[:2], [1, 2])
            model.predict(x[2:])
            np.testing.assert_array_equal(model[0].mean_, [0.5, 2.5])


if __name__ == "__main__":
    unittest.main()
