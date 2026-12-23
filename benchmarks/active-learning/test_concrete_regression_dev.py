import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from concrete_regression_dev import evaluate, read_source, repeat_audit


class ConcreteRegressionTest(unittest.TestCase):
    def test_repeat_bound_all_records_kept(self):
        x = np.array([[1, 2], [1, 2], [1, 2], [3, 4], [3, 4], [8, 9]])
        y = np.array([0., 4., 10., 5., 5., 200.])
        result = repeat_audit(x, y)
        self.assertEqual(result["records"], 6)
        self.assertEqual(result["distinct_vectors"], 3)
        self.assertEqual(result["repeated_vectors"], 2)
        self.assertEqual(result["records_in_repeated_vectors"], 5)
        self.assertEqual(result["excess_records"], 3)
        self.assertEqual(result["repeated_vectors_with_different_answers"], 1)
        self.assertEqual(result["deterministic_worst_error_lower_bound_mpa"], 5.)
        self.assertEqual(result["minimum_sum_absolute_error_on_observed_repeats_mpa"], 10.)
        self.assertAlmostEqual(result["observed_table_mae_lower_bound_mpa"], 10/6, places=6)

    def test_review_values_do_not_affect_fit(self):
        x = np.arange(12, dtype=float).reshape(6, 2)
        y = np.arange(6, dtype=float)
        a = evaluate(x, y, [0, 1, 2, 3], [4, 5], 43)
        y[4:] += 100
        b = evaluate(x, y, [0, 1, 2, 3], [4, 5], 43)
        np.testing.assert_allclose(np.array(b)[:, 0]-np.array(a)[:, 0], 100, atol=1e-6)

    def test_unpinned_file_refused(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "bad.csv"
            path.write_text("x,y\n1,2")
            with self.assertRaisesRegex(ValueError, "checksum"):
                read_source(path)
