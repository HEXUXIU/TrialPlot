import csv
from pathlib import Path
import tempfile
import unittest

import numpy as np

from agentic_automl.core import check_csv, prepare_splits
from agentic_automl.proposal import draft_csv_plan


class ConstantColumns(unittest.TestCase):
    def test_counts_training_pool_only_without_exposing_names_or_values(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            table = root / "sample.csv"
            output = root / "new-run"
            number = np.arange(32)
            y = np.where(number < 16, "closed", "open")
            _, _, _, _, pool, _, _, _ = prepare_splits(number.reshape(-1, 1), y, 17)
            pool = set(pool)
            rows = [
                [i, "-0.0" if i % 2 else "+0", "private-site" if i in pool else "other-site",
                 "not-a-feature", y[i]]
                for i in range(len(y))
            ]
            with table.open("w", newline="") as handle:
                writer = csv.writer(handle)
                writer.writerow(["measurement", "private-zero", "private-place", "ignored", "answer"])
                writer.writerows(rows)
            config = dict(categorical_columns=("private-place",), ignored_columns=("ignored",))
            original = table.read_bytes()
            check = check_csv(table, "answer", **config)
            self.assertEqual(check["features"], 3)
            self.assertEqual(check["feature_check"]["constant_training_pool_columns"], 2)
            self.assertNotIn("private", str(check))
            draft = draft_csv_plan(table, "Try my idea", "answer", output, **config)
            self.assertEqual(draft["feature_check"], check["feature_check"])
            self.assertIn("--categorical-column=private-place", draft["run_arguments"])
            self.assertNotIn("--ignore-column=private-zero", draft["run_arguments"])
            self.assertEqual(table.read_bytes(), original)
            self.assertFalse(output.exists())

    def test_no_advisory_when_all_inputs_vary_in_training_pool(self):
        with tempfile.TemporaryDirectory() as td:
            table = Path(td) / "sample.csv"
            table.write_text("x,answer\n" + "".join(f"{(7 * i) % 37},{i // 16}\n" for i in range(32)))
            self.assertNotIn("feature_check", check_csv(table, "answer"))
