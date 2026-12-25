import unittest
from unittest.mock import patch
import builtins
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from energy_regression_dev import choices, evaluate, read_archive


class EnergyRegressionTest(unittest.TestCase):
    def test_group_balance_retains_unique_candidates(self):
        x = np.column_stack((np.arange(15), np.arange(15) ** 2))
        groups = np.repeat([1, 2, 3], [7, 3, 5])
        for budget in (3, 6, 15):
            a = choices(x, groups, budget, 43)
            b = choices(x, groups, budget, 43)
            for u, v in zip(a, b):
                self.assertEqual(len(set(u)), budget)
                np.testing.assert_array_equal(u, v)
            g = groups[a[-1]]
            self.assertEqual(len(set(g[:3])), 3)
            if budget == 6:
                self.assertEqual(sorted(np.unique(g, return_counts=True)[1]), [2, 2, 2])

    def test_neither_model_fits_on_review_targets(self):
        x = np.arange(12, dtype=float).reshape(6, 2)
        y = np.column_stack((np.arange(6), np.arange(6) ** 2))
        base = evaluate(x, y, [0, 1, 2, 3], [4, 5], 43)
        # Selective alteration of review targets cannot affect the fit.
        # The constant prediction is [1.5, 2.5] and both review targets exceed it.
        self.assertEqual(base[0][0], [3.0, 18.0])
        z = y.copy()
        z[4:] += 100
        changed = evaluate(x, z, [0, 1, 2, 3], [4, 5], 43)
        for a, b in zip(base, changed):
            np.testing.assert_allclose(np.array(b[0]) - a[0], [100, 100], atol=1e-10)

    def test_wrong_archive_and_budget_rejected(self):
        with TemporaryDirectory() as tmp:
            p = Path(tmp) / "unknown.zip"
            p.write_bytes(b"not the pinned archive")
            original_import = builtins.__import__
            def no_workbook(name, *args, **kwargs):
                if name == "openpyxl":
                    raise AssertionError("unverified archive must not import workbook parser")
                return original_import(name, *args, **kwargs)
            with patch("builtins.__import__", side_effect=no_workbook):
                with self.assertRaisesRegex(ValueError, "checksum"):
                    read_archive(p)
        with self.assertRaisesRegex(ValueError, "budget"):
            choices(np.arange(4).reshape(2, 2), [0, 1], 3, 17)
