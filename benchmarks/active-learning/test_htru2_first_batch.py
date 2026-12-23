"""Small tests of the evaluator without network or the public archive."""
import tempfile
import unittest
from pathlib import Path

import numpy as np

from htru2_first_batch import measure, read_archive, validate_table


class HTRU2Test(unittest.TestCase):
    def test_source_guard(self):
        with tempfile.TemporaryDirectory() as root:
            p = Path(root) / "fake.zip"
            p.write_bytes(b"not the pinned archive")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                read_archive(p)

    def test_shape_and_duplicate_guards(self):
        a = np.column_stack([np.arange(32, dtype=float).reshape(4, 8), [0, 0, 1, 1]])
        self.assertEqual(validate_table(a)[0].shape, (4, 8))
        a[1, :8] = a[0, :8]
        with self.assertRaisesRegex(ValueError, "duplicate"):
            validate_table(a)
        a[1, 0] = np.nan
        with self.assertRaisesRegex(ValueError, "finite"):
            validate_table(a)
        with self.assertRaisesRegex(ValueError, "binary answer"):
            validate_table(np.ones((2, 8)))
        with self.assertRaisesRegex(ValueError, "binary classes"):
            validate_table(np.ones((2, 9)))

    def test_fixed_budget_repeat_and_counts(self):
        x = np.random.default_rng(12).normal(size=(100, 8))
        y = np.r_[np.zeros(80, dtype=int), np.ones(20, dtype=int)]
        a = measure(x, y, folds=2, seeds=(801,), budgets=(10,))
        self.assertEqual(a, measure(x, y, folds=2, seeds=(801,), budgets=(10,)))
        self.assertEqual(len(a["records"]), 2)
        for row in a["records"]:
            fold, _, budget, *arms = row
            self.assertEqual(budget, 10)
            self.assertEqual(len(arms), 4)
            self.assertEqual(a["fold_counts"][fold], [50, 10, 40, 10])
            for n, tn, tp in arms:
                self.assertTrue(0 <= n <= 10 and 0 <= tn <= 40 and 0 <= tp <= 10)
                if n == 0:
                    self.assertEqual((tn, tp), (40, 0))
                elif n == 10:
                    self.assertEqual((tn, tp), (0, 10))


if __name__ == "__main__":
    unittest.main()
