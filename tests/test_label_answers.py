import csv
import io
import hashlib
import os
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
from agentic_automl.label_plan import plan_labels, check_label_answers, export_label_answers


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


    def test_explicit_subset_export_is_exact_and_private(self):
        n = min(self.picked)
        self.edit(n,1,'  私人,"答案"\n下一行  ')
        output = self.root / "subset.csv"
        before = {p.name:p.read_bytes() for p in self.root.iterdir()}
        result = subprocess.run([sys.executable,"-m","agentic_automl","export-label-answers",
                                 "--original",str(self.source),"--csv",str(self.copy),
                                 "--plan",str(self.plan),"--output",str(output)],
                                capture_output=True,text=True)
        self.assertEqual(result.returncode,0,result.stderr)
        report = json.loads(result.stdout)
        self.assertEqual(report["completed_records"],[n])
        self.assertEqual(report["exported_records"],1)
        self.assertFalse(report["training_started"])
        self.assertEqual(report["exported_csv_sha256"],hashlib.sha256(output.read_bytes()).hexdigest())
        self.assertNotIn("私人",result.stdout)
        self.assertNotIn("private",output.read_text())
        with output.open(newline="", encoding="utf-8") as f:
            self.assertEqual(list(csv.reader(f)),[["x","answer"],[str(n),'  私人,"答案"\n下一行  ']])
        self.assertEqual(before,{p.name:p.read_bytes() for p in self.root.iterdir() if p != output})
        if os.name == "posix":
            self.assertEqual(output.stat().st_mode & 0o077,0)

    def test_export_refuses_empty_invalid_copy_and_existing_file(self):
        output = self.root / "subset.csv"
        with self.assertRaisesRegex(ValueError,"nothing to export"):
            export_label_answers(self.source,self.copy,self.plan,output)
        self.edit(min(self.picked),1,"true")
        self.edit(4,2,"changed")
        with self.assertRaisesRegex(ValueError,"non-answer field changed"):
            export_label_answers(self.source,self.copy,self.plan,output)
        self.assertFalse(output.exists())
        for path in (self.source,self.copy,output):
            if not path.exists():
                path.write_bytes(b"existing")
            old = path.read_bytes()
            with self.assertRaisesRegex(ValueError,"already exists"):
                export_label_answers(self.source,self.copy,self.plan,path)
            self.assertEqual(path.read_bytes(),old)
        self.assertFalse(any(p.name.startswith(".trialplot-answers-") for p in self.root.iterdir()))

    def test_export_race_does_not_replace_competing_file(self):
        self.edit(min(self.picked),1,"true")
        output = self.root / "subset.csv"
        def race(source,destination):
            destination.write_bytes(b"other writer")
            raise FileExistsError
        with patch("agentic_automl.label_plan.os.link",side_effect=race):
            with self.assertRaisesRegex(ValueError,"already exists"):
                export_label_answers(self.source,self.copy,self.plan,output)
        self.assertEqual(output.read_bytes(),b"other writer")
        self.assertFalse(any(p.name.startswith(".trialplot-answers-") for p in self.root.iterdir()))

    def test_export_failed_publish_removes_staging_file(self):
        self.edit(min(self.picked),1,"true")
        output = self.root / "subset.csv"
        before = {p.name:p.read_bytes() for p in self.root.iterdir()}
        with patch("agentic_automl.label_plan.os.link",side_effect=OSError("hard links unsupported")):
            with self.assertRaisesRegex(OSError,"hard links unsupported"):
                export_label_answers(self.source,self.copy,self.plan,output)
        self.assertEqual(before,{p.name:p.read_bytes() for p in self.root.iterdir()})


if __name__ == "__main__":
    unittest.main()
