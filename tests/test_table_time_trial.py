import csv
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from agentic_automl.table_time import check_table_time
from agentic_automl.table_time_trial import prepare_table_time_trial, checked_table_time_draft


class TableTimeTrialTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name)/"data.csv"
        self.rows = [(b*1000+c*100+i, f"private-label-{c}", f"b{b}", f"s{b}-{c}-{i}")
                     for b in range(4) for c in range(2) for i in range(12)]
        self.kw = dict(target="answer", features=["x"], batch_column="batch",
                       batches=["b0","b1","b2","b3"], group_column="sample")
        self.settings = dict(fit_history="all", fit_per_category=8, validation_per_category=3, seed=17)
        self.audit_path = self.path.with_name("audit.json")
        self.draft_path = self.path.with_name("draft.json")
        self.save()

    def save(self):
        with self.path.open("w",newline="") as f:
            csv.writer(f).writerows([["x","answer","batch","sample"],*self.rows])
        self.audit = check_table_time(self.path, **self.kw)
        self.audit_path.write_text(json.dumps(self.audit))

    def draft(self, **change):
        settings = {**self.settings, **change}
        return prepare_table_time_trial(self.path,self.audit,**self.kw,**settings)

    def test_matched_history_and_validation(self):
        d, rows, parts = self.draft()
        recent, _, rp = self.draft(fit_history="latest")
        self.assertEqual([len(parts[k]) for k in ("fit","validation","review")],[16,6,24])
        self.assertEqual(parts["validation"], rp["validation"])
        self.assertEqual(parts["review"], rp["review"])
        self.assertTrue(all(rows[i][2] == 1 for i in rp["fit"]))
        self.assertTrue(all(rows[i][2] < 2 for i in parts["fit"]))
        self.assertTrue(all(rows[i][2] == 2 for i in parts["validation"]))
        self.assertTrue(all(rows[i][2] == 3 for i in parts["review"]))
        self.assertEqual(len(set(sum(parts.values(),[]))),46)
        self.assertEqual(d["unused_earlier_records"],32)
        self.assertEqual(d["unused_validation_records"],18)
        self.assertFalse(d["training_started"])
        self.assertNotIn("private-label-",json.dumps(d))
        self.assertNotEqual(d["partition_sha256"],recent["partition_sha256"])

    def test_replay_and_tamper(self):
        d, rows, parts = self.draft()
        self.draft_path.write_text(json.dumps(d))
        self.assertEqual(checked_table_time_draft(self.path,self.draft_path),(d,rows,parts))
        d["partitions"]["fit"]["records"] += 1
        self.draft_path.write_text(json.dumps(d))
        with self.assertRaisesRegex(ValueError,"changed"):
            checked_table_time_draft(self.path,self.draft_path)

    def test_csv_changed_and_order_changed(self):
        d, _, _ = self.draft()
        with self.assertRaisesRegex(ValueError,"changed"):
            prepare_table_time_trial(self.path,self.audit,**{**self.kw,"batches":list(reversed(self.kw["batches"]))},**self.settings)
        self.path.write_bytes(self.path.read_bytes().replace(b"1000,",b"1900,",1))
        with self.assertRaisesRegex(ValueError,"changed"):
            self.draft()
        self.draft_path.write_text(json.dumps(d))
        with self.assertRaisesRegex(ValueError,"changed"):
            checked_table_time_draft(self.path,self.draft_path)

    def test_insufficient_recent_no_fallback(self):
        self.rows = [r for r in self.rows if not (r[2]=="b1" and r[1]=="private-label-1" and r[0]%100>=4)]
        self.save()
        self.draft()
        with self.assertRaisesRegex(ValueError,"fitting"):
            self.draft(fit_history="latest")
        with self.assertRaisesRegex(ValueError,"validation"):
            self.draft(validation_per_category=13)

    def test_repeated_and_shared_groups_stop(self):
        r=list(self.rows[-1]);r[0]=self.rows[0][0];self.rows[-1]=r
        self.save()
        with self.assertRaisesRegex(ValueError,"review missing"):
            self.draft()

    def test_invalid_settings(self):
        for k,v in (("fit_per_category",True),("validation_per_category",1),("seed",-1),("fit_history","random")):
            with self.subTest(k=k), self.assertRaises(ValueError):
                self.draft(**{k:v})

    def test_cli_no_ml_or_network_and_no_writes(self):
        script = """
import sys
class NoML:
    def find_spec(self,name,*args):
        if name.split('.')[0] in {'numpy','sklearn','joblib','scipy','pandas','threadpoolctl'}:
            raise AssertionError(name)
sys.meta_path.insert(0,NoML())
def check(event,args):
    if event.startswith('socket.'):
        raise AssertionError(event)
sys.addaudithook(check)
from agentic_automl.__main__ import main
main()
"""
        cmd=[sys.executable,"-c",script,"draft-table-time","--csv",str(self.path),
             "--audit",str(self.audit_path),"--target","answer","--feature-column","x",
             "--batch-column","batch","--group-column","sample","--fit-history","all",
             "--fit-per-category","8","--validation-per-category","3"]
        for b in self.kw["batches"]:cmd += ["--batch",b]
        before={p:p.read_bytes() for p in self.path.parent.iterdir()}
        a=subprocess.check_output(cmd)
        self.assertEqual(json.loads(a),self.draft()[0])
        self.assertEqual({p:p.read_bytes() for p in self.path.parent.iterdir()},before)
