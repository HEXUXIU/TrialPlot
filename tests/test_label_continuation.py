import csv
import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest

from agentic_automl.label_plan import plan_labels, check_label_answers, export_label_answers
from test_workflow import cli


class LabelContinuationTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.source = self.root / "partial.csv"
        self.copy = self.root / "copy.csv"
        self.plan = self.root / "proposal.json"
        self.out = self.root / "output.csv"
        self.source.write_text('x,y,answer,note\n1,1,old-one,"multiline\ntext"\n2,2,,note\n'
                               '3,3,old-three,note\n4,4,,note\n5,5,,note\n6,6,,note\n')
        self.copy.write_bytes(self.source.read_bytes())

    def proposal(self, method="uniform"):
        p = plan_labels(self.source,"answer",["x","y"],2,method,17,continue_existing=True)
        self.plan.write_text(json.dumps(p))
        return p

    def edit(self, record, answer):
        rows = list(csv.reader(io.StringIO(self.copy.read_text())))
        rows[record][2] = answer
        with self.copy.open("w",newline="") as f:
            csv.writer(f).writerows(rows)

    def test_opt_in_preserves_existing_and_selects_only_blanks(self):
        with self.assertRaisesRegex(ValueError,"answer already present"):
            plan_labels(self.source,"answer",["x","y"],2,"uniform",17)
        for method in ("uniform","representative"):
            before=self.source.read_bytes()
            args=("plan-labels","--csv",self.source,"--answer-column","answer",
                  "--feature-column","x","--feature-column","y","--budget",2,
                  "--seed",17,"--method",method,"--continue-existing")
            result=cli(*args)
            self.assertEqual(result.returncode,0,result.stderr)
            p=json.loads(result.stdout)
            self.assertEqual(p,self.proposal(method))
            self.assertEqual(p["plan_version"],2)
            self.assertEqual(p["existing_answered_records"],2)
            self.assertEqual(p["unanswered_records"],4)
            self.assertEqual(p["requested_answers"],2)
            indices=[r["data_record"] for r in p["suggested_records"]]
            self.assertEqual(len(set(indices)),2)
            self.assertTrue(set(indices)<={2,4,5,6})
            self.assertTrue(all(r["starting_file_line"]==r["data_record"]+2 for r in p["suggested_records"]))
            self.assertNotIn("old-one",result.stdout)
            self.assertFalse(p["training_started"])
            self.assertEqual(p["csv_sha256"],hashlib.sha256(before).hexdigest())
            self.assertEqual(before,self.source.read_bytes())

    def test_checked_export_keeps_prior_answers_and_partial_new_answers(self):
        p=self.proposal()
        n=p["suggested_records"][0]["data_record"]
        self.edit(n,"  new answer  ")
        checked=check_label_answers(self.source,self.copy,self.plan)
        self.assertEqual(checked["retained_answered_records"],2)
        self.assertEqual(checked["completed_records"],[n])
        self.assertEqual(len(checked["remaining_records"]),1)
        self.assertNotIn("old-",repr(checked))
        self.assertNotIn("new answer",repr(checked))
        before=[x.read_bytes() for x in (self.source,self.copy,self.plan)]
        exported=export_label_answers(self.source,self.copy,self.plan,self.out)
        self.assertEqual(exported["exported_records"],3)
        self.assertEqual(exported["retained_answered_records"],2)
        with self.out.open(newline="") as f:
            actual=list(csv.reader(f))
        expected={1:["1","1","old-one"],3:["3","3","old-three"],n:[str(n),str(n),"  new answer  "]}
        self.assertEqual(actual,[["x","y","answer"],*[expected[k] for k in sorted(expected)]])
        self.assertEqual(before,[x.read_bytes() for x in (self.source,self.copy,self.plan)])
        with self.assertRaisesRegex(ValueError,"output already exists"):
            export_label_answers(self.source,self.copy,self.plan,self.out)

    def test_previous_answer_edit_or_unreviewed_answer_refused(self):
        p=self.proposal()
        for value in ("","changed","old-one "):
            self.copy.write_bytes(self.source.read_bytes())
            self.edit(1,value)
            with self.assertRaisesRegex(ValueError,"previously provided answer changed"):
                export_label_answers(self.source,self.copy,self.plan,self.out)
            self.assertFalse(self.out.exists())
        self.copy.write_bytes(self.source.read_bytes())
        unselected=({2,4,5,6}-{r["data_record"] for r in p["suggested_records"]}).pop()
        self.edit(unselected,"unexpected")
        with self.assertRaisesRegex(ValueError,"outside the reviewed suggestion"):
            check_label_answers(self.source,self.copy,self.plan)

    def test_export_retained_when_no_new_answers_yet(self):
        self.proposal()
        report=export_label_answers(self.source,self.copy,self.plan,self.out)
        self.assertEqual(report["exported_records"],2)
        self.assertEqual(report["completed_records"],[])
        self.assertEqual(report["retained_answered_records"],2)

    def test_reject_no_prior_answers_and_exhausted_budget(self):
        with self.assertRaisesRegex(ValueError,"not enough unanswered"):
            plan_labels(self.source,"answer",["x","y"],5,"uniform",17,continue_existing=True)
        self.source.write_text("x,y,answer\n1,2,\n3,4,\n")
        with self.assertRaisesRegex(ValueError,"no existing answers"):
            plan_labels(self.source,"answer",["x","y"],1,"uniform",17,continue_existing=True)

    def test_old_plan_cannot_be_relabelled_as_continuation(self):
        p=self.proposal()
        p["existing_answered_records"]=3
        self.plan.write_text(json.dumps(p))
        self.copy.unlink()
        with self.assertRaisesRegex(ValueError,"does not match"):
            check_label_answers(self.source,self.copy,self.plan)
