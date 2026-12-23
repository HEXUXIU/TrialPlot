import csv
import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from agentic_automl import label_plan
from test_workflow import cli


class NextLabelPlanTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.source, self.copy, self.plan = (self.root / n for n in ("source.csv", "copy.csv", "first.json"))
        self.source.write_text("x,y,answer,note\n" + "".join(
            f"{i},{i*i},,invented-private-note\n" for i in range(1, 13)))
        self.first = label_plan.plan_labels(self.source, "answer", ["x", "y"], 4, "representative", 17)
        self.plan.write_text(json.dumps(self.first))
        self.copy.write_bytes(self.source.read_bytes())
        self.chosen = sorted(r["data_record"] for r in self.first["suggested_records"])
        self.edit(self.chosen[0], 2, "  old-private-answer  ")

    def edit(self, record, column, value):
        rows = list(csv.reader(io.StringIO(self.copy.read_text())))
        rows[record][column] = value
        with self.copy.open("w", newline="") as f:
            csv.writer(f).writerows(rows)

    def next(self, method="marginal-coverage"):
        return label_plan.plan_next_labels(self.source, self.copy, self.plan, 2, method, 17)

    def test_verified_next_matches_standalone_v2_without_raw_answers(self):
        before = {p: p.read_bytes() for p in self.root.iterdir()}
        for method in ("uniform", "representative", "marginal-coverage"):
            out = cli("plan-next-labels", "--original", self.source, "--csv", self.copy,
                      "--plan", self.plan, "--budget", 2, "--method", method)
            self.assertEqual(out.returncode, 0, out.stderr)
            actual = json.loads(out.stdout)
            self.assertEqual(actual, label_plan.plan_labels(
                self.copy, "answer", ["x", "y"], 2, method, 17, continue_existing=True))
            self.assertEqual(actual["existing_answered_records"], 1)
            self.assertNotIn(self.chosen[0], {r["data_record"] for r in actual["suggested_records"]})
            self.assertNotIn("private", out.stdout)
            self.assertFalse(actual["training_started"])
        self.assertEqual(before, {p: p.read_bytes() for p in self.root.iterdir()})

    def test_unreviewed_answer_and_nonanswer_edit_refuse(self):
        old = self.copy.read_bytes()
        outside = next(i for i in range(1, 13) if i not in self.chosen)
        self.edit(outside, 2, "unreviewed")
        with self.assertRaisesRegex(ValueError, "outside the reviewed suggestion"):
            self.next()
        self.copy.write_bytes(old)
        self.edit(self.chosen[0], 3, "modified note")
        with self.assertRaisesRegex(ValueError, "non-answer field changed"):
            self.next()

    def test_source_and_plan_drift_fail_before_opening_copy(self):
        self.copy.unlink()
        raw = self.source.read_bytes()
        self.source.write_bytes(raw + b"\n")
        with self.assertRaisesRegex(ValueError, "original CSV changed"):
            self.next()
        self.source.write_bytes(raw)
        self.first["suggested_records"][0]["data_record"] = 999
        self.plan.write_text(json.dumps(self.first))
        with self.assertRaisesRegex(ValueError, "does not match"):
            self.next()

    def test_checked_snapshot_not_reread_after_verification(self):
        old = self.copy.read_bytes()
        original_check = label_plan._check_label_answers
        def racing_check(*args, **kw):
            result = original_check(*args, **kw)
            self.edit(self.chosen[1], 0, "999")
            return result
        with patch.object(label_plan, "_check_label_answers", side_effect=racing_check):
            result = self.next()
        self.assertNotEqual(self.copy.read_bytes(), old)
        self.assertEqual(result["csv_sha256"], hashlib.sha256(old).hexdigest())
        expected = label_plan.plan_labels(self.copy, "answer", ["x", "y"], 2,
                                         "marginal-coverage", 17, snapshot=old,
                                         continue_existing=True)
        self.assertEqual(result, expected)

    def test_second_batch_check_and_third_proposal_resist_prior_answer_edit(self):
        second_plan = self.root / "second.json"
        proposal = self.next()
        second_plan.write_text(json.dumps(proposal))
        second = self.root / "second.csv"
        second.write_bytes(self.copy.read_bytes())
        rows = list(csv.reader(io.StringIO(second.read_text())))
        n = proposal["suggested_records"][0]["data_record"]
        rows[n][2] = "new"
        with second.open("w", newline="") as f:
            csv.writer(f).writerows(rows)
        result = label_plan.plan_next_labels(self.copy, second, second_plan, 2, "uniform", 17)
        self.assertEqual(result["existing_answered_records"], 2)
        self.assertFalse({n, self.chosen[0]} & {r["data_record"] for r in result["suggested_records"]})
        rows[self.chosen[0]][2] = rows[self.chosen[0]][2].strip()
        with second.open("w", newline="") as f:
            csv.writer(f).writerows(rows)
        with self.assertRaisesRegex(ValueError, "previously provided answer changed"):
            label_plan.plan_next_labels(self.copy, second, second_plan, 2, "uniform", 17)

    def test_no_completed_answers_refuses_continuation(self):
        self.copy.write_bytes(self.source.read_bytes())
        with self.assertRaisesRegex(ValueError, "no existing answers"):
            self.next("uniform")
