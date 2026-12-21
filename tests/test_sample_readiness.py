import csv
from pathlib import Path
import tempfile
import unittest

import numpy as np

from agentic_automl.core import prepare_splits
from test_workflow import cli


class SampleReadinessTest(unittest.TestCase):
    def test_identical_error_for_check_draft_and_training(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            table, output = root / "input.csv", root / "out"
            with table.open("w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(("measure", "answer"))
                offset = 0
                for n in (7, 5, 8):
                    lab = f"private-{offset}"
                    writer.writerows((offset + i, lab) for i in range(n))
                    writer.writerow((float(offset), lab))
                    offset += n
            cli_args = ("--csv", table, "--target", "answer")
            messages = []
            for command in ("check-csv", "draft-csv", "run"):
                extra = () if command == "check-csv" else ("--goal", "Demo", "--output", output)
                r = cli(command, *cli_args, *extra)
                self.assertEqual(r.returncode, 2, r.stderr)
                self.assertEqual(r.stdout, "")
                self.assertNotIn("private-", r.stderr)
                self.assertIn("2 of 3 categories", r.stderr)
                self.assertIn("At least 4 additional", r.stderr)
                messages.append(r.stderr)
                self.assertFalse(output.exists())
            self.assertEqual(len(set(messages)), 1)

    def test_one_category_and_excess_categories_have_distinct_next_steps(self):
        with self.assertRaisesRegex(ValueError, "only one answer category"):
            prepare_splits(np.arange(8).reshape(-1, 1), np.zeros(8), 17)
        with self.assertRaisesRegex(ValueError, "33 answer categories.*at most 32"):
            prepare_splits(np.arange(33).reshape(-1, 1), np.arange(33), 17)

    def test_exactly_eight_each_still_splits(self):
        x, y = np.arange(16).reshape(-1, 1), np.repeat([0, 1], 8)
        _, _, _, _, pool, val, test, _ = prepare_splits(x, y, 17)
        self.assertEqual(sum(map(len, (pool, val, test))), 16)
        for partition in (pool, val, test):
            self.assertEqual(set(y[partition]), {0, 1})
