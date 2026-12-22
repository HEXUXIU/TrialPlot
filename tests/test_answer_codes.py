import csv
from pathlib import Path
import tempfile
import unittest

import numpy as np

from agentic_automl.core import answer_code_columns, check_csv, prepare_splits, repeated_answer_lookup_columns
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


    def test_repeated_lookup_skips_bijections_unique_ids_conflicts_and_singletons(self):
        labels = np.array(["a"] * 4 + ["b"] * 4)
        columns = np.array([
            [10, 10, 11, 11, 20, 20, 21, 21],
            [0, 0, 0, 0, 1, 1, 1, 1],
            list(range(8)),
            ["p", "p", "q", "q", "r", "r", "s", "p"],
            [10, 10, 10, 11, 20, 20, 21, 21],
        ], dtype=object).T
        self.assertEqual(repeated_answer_lookup_columns(columns, labels, 2), [1])
        for n in (16, 17):
            values = np.repeat(np.arange(n), 2).reshape(-1, 1)
            self.assertEqual(repeated_answer_lookup_columns(values, values.ravel() % 2, 2),
                             [1] if n == 16 else [])

    def test_draft_lookup_uses_only_training_pool_and_keeps_inputs(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            table, out = p / "trial.csv", p / "not-started"
            xs = np.arange(64)
            labels = np.where(xs < 32, "private-a", "private-b")
            _, _, _, _, train, _, _, _ = prepare_splits(xs.reshape(-1, 1), labels, 17)
            values = ["private-held"] * len(xs)
            for label in set(labels):
                for j, i in enumerate(i for i in train if labels[i] == label):
                    values[i] = f"{label}-code-{j % 2}"
            with table.open("w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(["measurement", "status-code", "answer"])
                writer.writerows(zip(xs, values, labels))
            opts = dict(categorical_columns=("status-code",))
            check = check_csv(table, "answer", **opts)
            advice = check["feature_check"]["repeated_answer_lookups"]
            self.assertEqual(advice["first_input_column_positions"], [2])
            self.assertEqual(advice["count"], 1)
            self.assertNotIn("private-", str(check))
            self.assertNotIn("status-code", str(check))
            draft = draft_csv_plan(table, "try", "answer", out, **opts)
            self.assertEqual(draft["feature_check"], check["feature_check"])
            self.assertIn("--categorical-column=status-code", draft["run_arguments"])
            self.assertFalse(out.exists())
