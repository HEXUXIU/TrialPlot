import csv
from pathlib import Path
import tempfile
import unittest

import numpy as np

from agentic_automl.core import answer_code_columns, check_csv, prepare_splits
from agentic_automl.proposal import draft_csv_plan


class AnswerCodes(unittest.TestCase):
    def test_only_exact_bijections_inside_pool_across_column_blocks(self):
        y = np.tile([0, 1, 2], 10)
        X = np.tile(np.arange(len(y))[:, None], (1, 66))
        X[:, 0] = (y > 0)  # Two classes share a code.
        X[:, 1] = 17  # Constant, not a code.
        X[:, 31] = 50 - y  # Inverted numeric codes.
        X[:, 32] = y
        X[-1, 32] = 999  # The last row is outside the training pool.
        X[:, 65] = y
        X[7, 65] = -1  # One mismatch within the training pool.
        self.assertEqual(answer_code_columns(X, y, np.arange(29)), [32, 33])

    def test_advisory_can_be_reviewed_without_automatic_exclusion_or_values(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            path = root / "fixture.csv"
            out = root / "not-started"
            labels = np.where(np.arange(32) < 16, "private-a", "private-b")
            _, _, _, _, train, _, _, _ = prepare_splits(np.arange(32).reshape(-1, 1), labels, 17)
            with path.open("w", newline="") as handle:
                writer = csv.writer(handle)
                writer.writerow(["measurement", "answer", "secret-code", "note"])
                writer.writerows(((7 * i) % 37, label, label if i in train else f"held-{i}", "extra")
                                 for i, label in enumerate(labels))
            config = dict(categorical_columns=("secret-code",), ignored_columns=("note",))
            check = check_csv(path, "answer", **config)
            finding = check["feature_check"]["exact_answer_codes"]
            self.assertEqual(finding["first_input_column_positions"], [2])
            self.assertEqual(finding["count"], 1)
            self.assertNotIn("private-", str(check))
            self.assertNotIn("secret-code", str(check))
            plan = draft_csv_plan(path, "Example", "answer", out, **config)
            self.assertEqual(plan["feature_check"], check["feature_check"])
            self.assertNotIn("--ignore-column=secret-code", plan["run_arguments"])
            self.assertFalse(out.exists())
            removed = check_csv(path, "answer", ignored_columns=("note", "secret-code"))
            self.assertNotIn("feature_check", removed)
