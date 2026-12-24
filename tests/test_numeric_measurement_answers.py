import csv
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from agentic_automl.numeric_measurement_plan import (
    plan_numeric_measurements, check_measurement_answers, run_measurement_model,
)
from test_workflow import cli
import numpy as np
from agentic_automl.numeric_run import predict_numeric, metrics, fit_menu


class MeasurementAnswerTest(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        root=Path(self.tmp.name)
        self.candidate=root/"candidate.csv"; self.answered=root/"answered.csv"; self.plan=root/"plan.json"
        self.rows=[[str(i),str(i%7),"",f"private-{i//4}","private\nnotes"] for i in range(40)]
        self.header=["x","z","result","group","note"]
        self.write(self.candidate,self.rows)
        plan=plan_numeric_measurements(self.candidate,"result",["x","z"],"group",17,8,4,4,
                                       acquisition="uniform")
        self.plan.write_text(json.dumps(plan))
        self.parts={k:[r["data_record"]-1 for r in v["record_locations"]] for k,v in plan["partitions"].items()}
        self.wanted=set(sum(self.parts.values(),[]))
        self.filled=[r.copy() for r in self.rows]
        for i in self.wanted:
            self.filled[i][2]=str(1000+i)
        self.write(self.answered,self.filled)

    def write(self,path,rows,header=None):
        with path.open("w",newline="") as stream:
            w=csv.writer(stream)
            w.writerow(self.header if header is None else header)
            w.writerows(rows)

    def check(self):
        return check_measurement_answers(self.candidate,self.answered,self.plan)

    def test_complete_copy_stays_read_only_and_anonymous(self):
        before={p:p.read_bytes() for p in (self.candidate,self.answered,self.plan)}
        with patch("joblib.load",side_effect=AssertionError("load")), \
             patch("sklearn.linear_model.Ridge.fit",side_effect=AssertionError("fit")):
            r=self.check()
        self.assertEqual(r["state"],"numeric_measurements_checked")
        self.assertEqual(r["total_recorded_answers"],16)
        self.assertEqual(r["total_missing_answers"],0)
        for p,key in ((self.candidate,"candidate_csv_sha256"),(self.plan,"plan_sha256"),(self.answered,"answered_csv_sha256")):
            self.assertEqual(r[key],hashlib.sha256(before[p]).hexdigest())
        self.assertFalse(r["training_started"])
        self.assertNotIn("private",json.dumps(r))
        self.assertNotIn("1000",json.dumps(r))
        self.assertEqual(before,{p:p.read_bytes() for p in before})

    def test_partial_counts_and_locations_agree_with_roles(self):
        rows=[r.copy() for r in self.filled]
        for name in self.parts:
            rows[self.parts[name][0]][2]=""
        self.write(self.answered,rows)
        r=self.check()
        self.assertEqual(r["state"],"numeric_measurements_incomplete")
        self.assertEqual(r["total_recorded_answers"],13)
        for name,v in r["partitions"].items():
            self.assertEqual(v["missing_record_numbers"],[self.parts[name][0]+1])
            self.assertEqual(v["requested_answers"]-v["recorded_answers"],1)

    def test_non_answer_changes_and_outside_answers_refused(self):
        for i,j,v,regex in [(0,0,"999","non-answer"),(0,3,"other","non-answer"),
                            (0,4,"new","non-answer"),
                            (next(i for i in range(40) if i not in self.wanted),2,"1","outside"),
                            (next(iter(self.wanted)),2,"NaN","finite")]:
            rows=[r.copy() for r in self.filled];rows[i][j]=v
            self.write(self.answered,rows)
            with self.assertRaisesRegex(ValueError,regex):
                self.check()
        self.write(self.answered,self.filled[::-1])
        with self.assertRaisesRegex(ValueError,"non-answer"):
            self.check()
        self.write(self.answered,self.filled[:-1])
        with self.assertRaisesRegex(ValueError,"number of data records"):
            self.check()

    def test_duplicate_or_forged_plan_and_changed_original_refused(self):
        original=self.plan.read_bytes()
        plan=json.loads(original)
        plan["partitions"]["fit"]["record_locations"][0]["data_record"]=next(i+1 for i in range(40) if i not in self.wanted)
        self.plan.write_text(json.dumps(plan))
        with self.assertRaisesRegex(ValueError,"does not match"):
            self.check()
        self.plan.write_text('{"state":1,"state":2}')
        with self.assertRaisesRegex(ValueError,"repeats a field"):
            self.check()
        self.plan.write_bytes(original)
        self.candidate.write_bytes(self.candidate.read_bytes()+b"\n")
        with self.assertRaisesRegex(ValueError,"candidate CSV changed"):
            self.check()

    def test_cli_result_matches_without_model(self):
        result=cli("check-numeric-measurement-answers","--candidate",self.candidate,
                   "--answered",self.answered,"--plan",self.plan)
        self.assertEqual(result.returncode,0,result.stderr)
        self.assertEqual(json.loads(result.stdout),self.check())

    def train(self, output, receipt=None):
        r=self.check() if receipt is None else receipt
        return run_measurement_model(self.candidate,self.answered,self.plan,output,
                                     confirmed_plan_sha256=r["plan_sha256"],
                                     confirmed_answered_sha256=r["answered_csv_sha256"])

    def test_verified_training_preserves_roles_and_predicts(self):
        out=self.candidate.parent/"model"
        report=self.train(out)
        self.assertEqual(report["state"],"numeric_measurement_model_exported")
        self.assertEqual([report[k] for k in ("training_labels","validation_labels","review_labels")],[8,4,4])
        with np.load(out/"split.npz",allow_pickle=False) as f:
            for role,key in (("fit","acquired"),("validation","validation"),("review","review")):
                np.testing.assert_array_equal(f[key],self.parts[role])
        review=self.parts["review"]
        prediction=self.candidate.parent/"predict.csv"
        prediction.write_text("x,z\n"+"".join(f"{i},{i%7}\n" for i in review))
        direct=predict_numeric(out,prediction)["predictions"]
        self.assertEqual(report["review"],metrics([1000+i for i in review],direct,profile=True))
        # An independent direct recipe evaluation on exactly the plan positions.
        x=np.array([[i,i%7] for i in range(40)],dtype=float)
        y=np.array([1000+i for i in range(40)],dtype=float)
        model,_,scores,name=fit_menu(x,y,self.parts["fit"],self.parts["validation"],17)
        self.assertEqual(report["validation"],scores)
        self.assertEqual(report["selected_model"],name)
        np.testing.assert_array_equal(direct,model.predict(x[review]))
        r=self.check()
        second=self.candidate.parent/"second"
        result=cli("run-numeric-measurements","--candidate",self.candidate,
                   "--answered",self.answered,"--plan",self.plan,
                   "--confirmed-plan-sha256",r["plan_sha256"],
                   "--confirmed-answered-sha256",r["answered_csv_sha256"],"--output",second)
        self.assertEqual(result.returncode,0,result.stderr)
        self.assertEqual(json.loads(result.stdout),report)
        for p in out.iterdir():
            self.assertEqual(p.read_bytes(),(second/p.name).read_bytes())

    def test_incomplete_stale_or_conflicting_output_refused_before_fit(self):
        out=self.candidate.parent/"model"
        r=self.check()
        with patch("agentic_automl.numeric_run.fit_menu",side_effect=AssertionError("unexpected fit")):
            self.filled[self.parts["review"][0]][2]=""
            self.write(self.answered,self.filled)
            with self.assertRaisesRegex(ValueError,"changed"):
                self.train(out,r)
            with self.assertRaisesRegex(ValueError,"missing"):
                self.train(out)
            self.assertFalse(out.exists())
            self.filled[self.parts["review"][0]][2]="100"
            self.write(self.answered,self.filled)
            r=self.check()
            self.plan.write_bytes(self.plan.read_bytes()+b"\n")
            with self.assertRaisesRegex(ValueError,"changed"):
                self.train(out,r)
            out.mkdir()
            with self.assertRaisesRegex(ValueError,"already exists"):
                self.train(out)

    def test_review_is_not_passed_to_fit_or_selection_and_model_unchanged(self):
        out=self.candidate.parent/"first"
        real_fit=fit_menu
        with patch("agentic_automl.numeric_run.fit_menu",wraps=real_fit) as spy:
            a=self.train(out)
            x,y,fit,val,seed=spy.call_args.args
            np.testing.assert_array_equal(y,[1000+i for i in self.parts["fit"]+self.parts["validation"]])
            self.assertEqual(len(x),12)
            np.testing.assert_array_equal(fit,np.arange(8))
            np.testing.assert_array_equal(val,np.arange(8,12))
        for i in self.parts["review"]:
            self.filled[i][2]=str(10000+i)
        self.write(self.answered,self.filled)
        second=self.candidate.parent/"second"
        b=self.train(second)
        self.assertEqual(a["validation"],b["validation"])
        self.assertEqual(a["selected_model"],b["selected_model"])
        self.assertNotEqual(a["review"],b["review"])
        self.assertEqual((out/"numeric-model.joblib").read_bytes(),(second/"numeric-model.joblib").read_bytes())

    def test_training_uses_checked_bytes_not_reopened_answered_file(self):
        from agentic_automl.numeric_measurement_plan import checked_measurement_answers
        first=self.candidate.parent/"first"
        a=self.train(first)
        receipt=self.check()
        def snapshot_then_change(*args):
            checked=checked_measurement_answers(*args)
            self.answered.write_text("not the checked CSV")
            return checked
        second=self.candidate.parent/"second"
        with patch("agentic_automl.numeric_measurement_plan.checked_measurement_answers",
                   side_effect=snapshot_then_change):
            b=self.train(second,receipt)
        self.assertEqual(a,b)
        for p in first.iterdir():
            self.assertEqual(p.read_bytes(),(second/p.name).read_bytes())
