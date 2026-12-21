import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from agentic_automl.core import summarize_csv_groups
from test_workflow import cli


class GroupSummaryTests(unittest.TestCase):
    def test_read_only_summary_works_when_full_preflight_refuses(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            path = folder / "examples.csv"
            rows = [(i, "private-first-batch" if i < 8 else f"private-other-{i % 5}",
                     "private-rare" if i < 8 else "private-common") for i in range(38)]
            source = "x,kiln,outcome\n" + "".join(f"{x},{g},{y}\n" for x, g, y in rows)
            source += "0,private-first-batch,private-rare\n"
            path.write_text(source)
            args = ("check-csv", "--csv", path, "--target", "outcome", "--group-column", "kiln")
            result = cli(*args, "--group-summary")
            self.assertEqual(result.returncode, 0, result.stderr)
            report = json.loads(result.stdout)
            self.assertEqual((report["records"], report["distinct_examples"], report["distinct_groups"],
                              report["fewest_groups_for_an_answer"], report["answers_below_group_minimum"]),
                             (39, 38, 6, 1, 1))
            self.assertNotIn("private-", result.stdout)
            self.assertNotIn("training_label_budget", report)
            refused = cli(*args)
            self.assertEqual(refused.returncode, 2, refused.stderr)
            self.assertIn("appears in 1 distinct groups", refused.stderr)
            self.assertEqual(path.read_text(), source)
            self.assertEqual(list(folder.iterdir()), [path])

    def test_equal_input_in_different_groups_fails_instead_of_claiming_coverage(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "examples.csv"
            path.write_text("x,group,target\n0,first,a\n-0,second,a\n")
            with self.assertRaisesRegex(ValueError, "duplicate feature rows span different groups"):
                summarize_csv_groups(path, "target", group_column="group")

    def test_summary_never_splits_even_when_counts_clear_minima(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "examples.csv"
            path.write_text("x,group,target\n" + "".join(
                f"{i},{i % 5},{i % 2}\n" for i in range(20)))
            with patch("agentic_automl.core.grouped_split", side_effect=AssertionError("attempted split")):
                report = summarize_csv_groups(path, "target", group_column="group")
            self.assertEqual(report["answers_below_group_minimum"], 0)
            self.assertIn("does not prove", report["limits"])

    def test_incompatible_options(self):
        args = ("check-csv", "--csv", "not-opened.csv", "--group-summary")
        for extra, message in [((), "requires --group-column"),
                               (("--seed", "17"), "cannot be combined with --seed"),
                               (("--header-only",), "not allowed with argument")]:
            with self.subTest(extra=extra):
                p = cli(*args, *extra)
                self.assertEqual(p.returncode, 2, p.stderr)
                self.assertIn(message, p.stderr)
