import csv
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from agentic_automl.label_plan import plan_labels, check_label_answers


class AnswerCheckTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.source, self.copy, self.plan = [self.root / name for name in ("source.csv", "copy.csv", "plan.json")]
        self.source.write_text('x,answer,note\n1,,"private\nline"\n2,,note\n3,,note\n4,,note\n')
        self.proposal=plan_labels(self.source,"answer",["x"],2,"uniform",17)
        self.plan.write_text(json.dumps(self.proposal))
        self.picked={r["data_record"] for r in self.proposal["suggested_records"]}
        self.copy.write_bytes(self.source.read_bytes())

    def edit(self, record, column, value):
        rows=list(csv.reader(io.StringIO(self.copy.read_text())))
        rows[record][column]=value
        with self.copy.open("w", newline="") as f:
            csv.writer(f).writerows(rows)

    def test_partial_presence_without_writes_or_values(self):
        n=min(self.picked)
        self.edit(n,1,"secretAnswer")
        before={p.name:p.read_bytes() for p in self.root.iterdir()}
        result=subprocess.run([sys.executable,"-m","agentic_automl","check-label-answers",
                              "--original",str(self.source),"--csv",str(self.copy),"--plan",str(self.plan)],
                              capture_output=True,text=True)
        self.assertEqual(result.returncode,0,result.stderr)
        data=json.loads(result.stdout)
        self.assertEqual(data["completed_records"],[n])
        self.assertEqual(set(data["remaining_records"]),self.picked-{n})
        self.assertFalse(data["training_started"])
        self.assertNotIn("secretAnswer",result.stdout)
        self.assertNotIn("private",result.stdout)
        self.assertEqual(before,{p.name:p.read_bytes() for p in self.root.iterdir()})

    def test_completed_and_reordered_copy(self):
        for n in self.picked:
            self.edit(n,1,"answer")
        result=check_label_answers(self.source,self.copy,self.plan)
        self.assertEqual(set(result["completed_records"]),self.picked)
        self.assertEqual(result["remaining_records"],[])
        rows=list(csv.reader(io.StringIO(self.copy.read_text())))
        rows[1],rows[2]=rows[2],rows[1]
        with self.copy.open("w", newline="") as f:
            csv.writer(f).writerows(rows)
        with self.assertRaisesRegex(ValueError,"non-answer field changed"):
            check_label_answers(self.source,self.copy,self.plan)

    def test_unreviewed_answer_rejected(self):
        self.edit(next(i for i in range(1,5) if i not in self.picked),1,"private")
        with self.assertRaisesRegex(ValueError,"outside the reviewed suggestion"):
            check_label_answers(self.source,self.copy,self.plan)

    def test_non_answer_change_rejected(self):
        self.edit(1,2,"changed")
        with self.assertRaisesRegex(ValueError,"non-answer field changed"):
            check_label_answers(self.source,self.copy,self.plan)

    def test_changed_source_precedes_copy_read(self):
        self.source.write_bytes(self.source.read_bytes()+b"5,,note\n")
        self.copy.unlink()
        with self.assertRaisesRegex(ValueError,"original CSV changed"):
            check_label_answers(self.source,self.copy,self.plan)

    def test_changed_proposal_rejected(self):
        self.proposal["suggested_records"][0]["data_record"]=99
        self.plan.write_text(json.dumps(self.proposal))
        self.copy.unlink()
        with self.assertRaisesRegex(ValueError,"does not match"):
            check_label_answers(self.source,self.copy,self.plan)

    def test_duplicate_plan_field_rejected(self):
        self.plan.write_text('{"plan_version":1,"plan_version":1}')
        with self.assertRaisesRegex(ValueError,"repeats a field"):
            check_label_answers(self.source,self.copy,self.plan)


if __name__ == "__main__":
    unittest.main()
