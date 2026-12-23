import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from agentic_automl.core import summarize_csv_answers
from test_workflow import cli


class AnswerSummaryTests(unittest.TestCase):
    def test_named_shortfall_is_explicit_and_counts_distinct_inputs(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            path = root / "examples.csv"
            source = ("measure,target\n" + "".join(f"{i},private-common\n" for i in range(20))
                      + "".join(f"{i},private-rare\n" for i in range(20, 26))
                      + "20.0, private-rare \n")
            path.write_text(source)
            flags = ("check-csv", "--csv", path)
            normal = cli(*flags)
            self.assertEqual(normal.returncode, 2, normal.stderr)
            self.assertEqual(normal.stdout, "")
            self.assertNotIn("private-", normal.stderr)
            self.assertIn("At least 2 additional", normal.stderr)
            opt = cli(*flags, "--answer-summary")
            self.assertEqual(opt.returncode, 0, opt.stderr)
            report = json.loads(opt.stdout)
            self.assertEqual(report["answers"], [
                {"answer": "private-common", "distinct_inputs": 20, "additional_distinct_inputs_to_minimum": 0},
                {"answer": "private-rare", "distinct_inputs": 6, "additional_distinct_inputs_to_minimum": 2},
            ])
            self.assertEqual(report["records"], 27)
            self.assertEqual(report["distinct_examples"], 26)
            self.assertTrue(report["at_least_two_answer_categories_present"])
            self.assertFalse(report["training_started"])
            self.assertEqual(report["csv_snapshot_sha256"], hashlib.sha256(path.read_bytes()).hexdigest())
            self.assertIn("not how many requests", report["limits"])
            self.assertIn("includes answer names", report["sharing_note"])
            self.assertEqual(path.read_text(), source)
            self.assertEqual(list(root.iterdir()), [path])

    def test_one_category_does_not_invent_an_absent_answer(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "one.csv"
            path.write_text("x,target\n" + "".join(f"{i},known\n" for i in range(8)))
            report = summarize_csv_answers(path, "target")
            self.assertEqual(report["answer_categories"], 1)
            self.assertFalse(report["at_least_two_answer_categories_present"])
            self.assertEqual(report["answers"], [
                {"answer": "known", "distinct_inputs": 8, "additional_distinct_inputs_to_minimum": 0},
            ])
            self.assertIn("absent category cannot be inferred", report["limits"])

    def test_mixed_and_ignored_columns_use_training_identity_without_split(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "mix.csv"
            path.write_text("x,material,source,comment,target\n0,wood,batch-a,first,a\n"
                            "-0,wood,batch-a,second,a\n0,metal,batch-a,third,a\n1,wood,batch-b,last,b\n")
            with patch("agentic_automl.core.train_test_split", side_effect=AssertionError("split")), \
                 patch("agentic_automl.core.grouped_split", side_effect=AssertionError("split")):
                result = summarize_csv_answers(path, "target", categorical_columns=["material"],
                                               group_column="source", ignored_columns=["comment"])
            self.assertEqual(result["distinct_examples"], 3)
            self.assertEqual([x["distinct_inputs"] for x in result["answers"]], [2, 1])
            self.assertNotIn("batch-", json.dumps(result))
            self.assertNotIn("wood", json.dumps(result))
            path.write_text("x,source,target\n0,first,a\n-0,second,a\n")
            with self.assertRaisesRegex(ValueError, "duplicate feature rows span different groups"):
                summarize_csv_answers(path, "target", group_column="source")
            path.write_text("x,target\n0,a\n-0,b\n")
            with self.assertRaisesRegex(ValueError, "duplicate feature rows have conflicting labels"):
                summarize_csv_answers(path, "target")

    def test_refuses_too_many_categories_and_nonsensical_modes(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "too-many.csv"
            path.write_text("x,target\n" + "".join(f"{i},private-{i}\n" for i in range(33)))
            r = cli("check-csv", "--csv", path, "--answer-summary")
            self.assertEqual(r.returncode, 2, r.stderr)
            self.assertIn("at most 32", r.stderr)
            self.assertEqual(r.stdout, "")
            self.assertNotIn("private-", r.stderr)
        base = ("check-csv", "--csv", "not-opened.csv", "--answer-summary")
        for extra, message in [
            (("--seed","17"), "does not split data"),
            (("--header-only",), "not allowed with argument"),
            (("--group-summary",), "not allowed with argument"),
            (("--also-count-marker", "x"), "requires --blank-column"),
        ]:
            with self.subTest(extra=extra):
                r = cli(*base, *extra)
                self.assertEqual(r.returncode, 2)
                self.assertIn(message, r.stderr)

    def test_summary_does_not_split_when_counts_are_sufficient(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "enough.csv"
            path.write_text("x,target\n" + "".join(f"{i},{i%2}\n" for i in range(16)))
            with patch("agentic_automl.core.train_test_split", side_effect=AssertionError("split")):
                report = summarize_csv_answers(path, "target")
            self.assertEqual([x["additional_distinct_inputs_to_minimum"] for x in report["answers"]], [0, 0])
            self.assertIn("does not prove a suitable split", report["limits"])
