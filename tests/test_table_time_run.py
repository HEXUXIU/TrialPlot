import csv
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from agentic_automl.table_time import check_table_time
from agentic_automl.table_time_trial import prepare_table_time_trial
from agentic_automl.table_time_run import run_table_time, predict_table_time, MANIFEST, MODEL


class TableTimeRunTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.path = self.root/"data.csv"
        self.draft = self.root/"draft.json"
        self.output = self.root/"bundle"
        self.rows = [(b*0.2+c*100+i*0.01, f"answer-{c}", f"b{b}")
                     for b in range(4) for c in range(2) for i in range(12)]
        self.kw = dict(target="answer", features=["x"], batch_column="batch", batches=["b0","b1","b2","b3"])
        self.save()
        self.pred = self.root/"new.csv"
        self.pred.write_text("x\n0\n100\n")

    def save(self):
        with self.path.open("w",newline="") as f:
            csv.writer(f).writerows([["x","answer","batch"],*self.rows])
        audit = check_table_time(self.path, **self.kw)
        d,_,self.parts = prepare_table_time_trial(self.path,audit,**self.kw,
                     fit_history="all",fit_per_category=8,validation_per_category=3)
        self.draft.write_text(json.dumps(d))

    def test_export_replay_prediction_and_fixed_indices(self):
        import numpy as np
        before = self.path.read_bytes()
        r = run_table_time(self.path,self.draft,self.output)
        other = self.root/"other"
        r2 = run_table_time(self.path,self.draft,other)
        self.assertEqual(r,r2)
        self.assertEqual(r["review"]["records"],24)
        self.assertEqual(r["review"]["correct"],24)
        for p in self.output.iterdir():
            self.assertEqual(p.read_bytes(),(other/p.name).read_bytes(),p.name)
        with np.load(self.output/"split.npz") as split:
            for k,v in self.parts.items():
                self.assertEqual(split[k].tolist(),v)
        portable=self.root/"portable";portable.mkdir()
        for file in (MODEL,MANIFEST):
            shutil.copyfile(self.output/file,portable/file)
        self.assertEqual(predict_table_time(portable,self.pred)["predictions"],["answer-0","answer-1"])
        self.assertEqual(self.path.read_bytes(),before)

    def test_fit_and_selection_only_correct_roles(self):
        import numpy as np
        calls=[]
        class Model:
            def __init__(self,name,reverse): self.name=name;self.reverse=reverse
            def fit(self,x,y):
                calls.append(("fit",self.name,x[:,0].tolist()))
            def predict(self,x):
                calls.append(("predict",self.name,x[:,0].tolist()))
                a = (x[:,0]>50).astype(int)
                if self.reverse:a=1-a
                return np.array([f"answer-{n}" for n in a])
        with patch("agentic_automl.table_time_run._recipes",return_value=[("bad",Model("bad",True)),("good",Model("good",False))]), patch("joblib.dump",side_effect=RuntimeError("end after observing review")):
            with self.assertRaisesRegex(RuntimeError,"end after"):
                run_table_time(self.path,self.draft,self.output)
        fit = [self.rows[i][0] for i in self.parts["fit"]]
        val = [self.rows[i][0] for i in self.parts["validation"]]
        review = [self.rows[i][0] for i in self.parts["review"]]
        self.assertEqual(calls,[("fit","bad",fit),("predict","bad",val),("fit","good",fit),("predict","good",val),("predict","good",review)])
        self.assertFalse(self.output.exists())

    def test_changed_csv_and_existing_output_stop(self):
        self.path.write_bytes(self.path.read_bytes().replace(b"100.0,",b"100.05,",1))
        with patch("agentic_automl.table_time_run._recipes") as recipes:
            with self.assertRaisesRegex(ValueError,"changed"):
                run_table_time(self.path,self.draft,self.output)
            recipes.assert_not_called()
        self.assertFalse(self.output.exists())
        self.save()
        self.output.mkdir()
        with self.assertRaisesRegex(ValueError,"already exists"):
            run_table_time(self.path,self.draft,self.output)

    def test_bad_schema_and_changed_model_stop_before_load(self):
        run_table_time(self.path,self.draft,self.output)
        with patch("joblib.load") as load:
            self.pred.write_text("x,answer\n1,answer-0\n")
            with self.assertRaisesRegex(ValueError,"precisely"):
                predict_table_time(self.output,self.pred)
            self.pred.write_text("x\n1e200\n")
            with self.assertRaisesRegex(ValueError,"numerical range"):
                predict_table_time(self.output,self.pred)
            self.pred.write_text("x\n1\n")
            with (self.output/MODEL).open("ab") as f:f.write(b"changed")
            with self.assertRaisesRegex(ValueError,"fingerprint"):
                predict_table_time(self.output,self.pred)
            load.assert_not_called()

    def test_confirmation_flags_required(self):
        cmd=[sys.executable,"-m","agentic_automl","run-table-time","--csv",str(self.path),"--draft",str(self.draft),"--output",str(self.output)]
        r=subprocess.run(cmd,capture_output=True,text=True)
        self.assertEqual(r.returncode,2)
        self.assertFalse(self.output.exists())
        self.assertIn("--confirm-draft",r.stderr)
        r=subprocess.run([sys.executable,"-m","agentic_automl","predict-table-time","--csv",str(self.pred),"--bundle",str(self.output)],capture_output=True,text=True)
        self.assertEqual(r.returncode,2)
        self.assertIn("--trust-local-model",r.stderr)
