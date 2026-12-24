import csv
import hashlib
import json
import random
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from agentic_automl.numeric_trial import prepare_numeric
from agentic_automl.numeric_run import check_numeric_input_range, predict_numeric, run_numeric
from agentic_automl.numeric_measurement_plan import (
    plan_numeric_measurements, check_measurement_answers, run_measurement_model,
)
from test_workflow import cli


class NumericInputRangeTest(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name)
        self.pool=self.root/"pool.csv";self.pred=self.root/"new.csv"
        self.plan=self.root/"plan.json";self.bundle=self.root/"model"
        self.rows=[[i,100+i%7,2*i+7,f"secret-{i//8}"] for i in range(80)]
        self.write(self.pool,["x","z","answer","group"],self.rows)
        self.plan.write_text(json.dumps(prepare_numeric(self.pool,"answer",["x","z"],"group")[0]))
        run_numeric(self.pool,self.plan,12,self.bundle)

    def write(self,path,header,rows):
        with path.open("w",newline="") as stream:
            writer=csv.writer(stream);writer.writerow(header);writer.writerows(rows)

    def check(self,**kwargs):
        return check_numeric_input_range(self.bundle,self.pool,self.pred,**kwargs)

    def test_boundary_counts_per_column_and_per_record_no_prediction(self):
        self.write(self.pred,["x","z"],[[0,100],[79,106],[-1,107],[80,99],[1,102]])
        before={p:p.read_bytes() for p in [self.pool,self.pred,*self.bundle.iterdir()]}
        with patch("joblib.load",side_effect=AssertionError("load")), \
             patch("agentic_automl.numeric_run._predict_rows",side_effect=AssertionError("predict")), \
             patch("agentic_automl.numeric_run.fit_menu",side_effect=AssertionError("fit")):
            r=self.check()
            located=self.check(locate=True)
        self.assertEqual(r["original_records"],80)
        self.assertEqual(r["prediction_records"],5)
        self.assertEqual(r["records_outside_any_original_column_range"],2)
        self.assertEqual(r["records_within_all_original_column_ranges"],3)
        self.assertEqual(r["measurements"],[
            {"measurement":"x","below_original_minimum":1,"above_original_maximum":1},
            {"measurement":"z","below_original_minimum":1,"above_original_maximum":1}])
        self.assertEqual(located.pop("first_outside_record_numbers"),[3,4])
        self.assertEqual(r,located)
        self.assertFalse(r["prediction_started"] or r["training_started"])
        self.assertNotIn("secret-",json.dumps(r))
        self.assertEqual(r["prediction_csv_sha256"],hashlib.sha256(before[self.pred]).hexdigest())
        self.assertEqual(r["original_csv_sha256"],hashlib.sha256(before[self.pool]).hexdigest())
        self.assertEqual(before,{p:p.read_bytes() for p in before})

    def test_random_recount_and_location_limit(self):
        rng=random.Random(42)
        rows=[(rng.randint(-40,120),rng.randint(90,115)) for _ in range(1000)]
        self.write(self.pred,["x","z"],rows)
        r=self.check(locate=True)
        expected=[i+1 for i,(x,z) in enumerate(rows) if x<0 or x>79 or z<100 or z>106]
        self.assertEqual(r["records_outside_any_original_column_range"],len(expected))
        self.assertEqual(r["first_outside_record_numbers"],expected[:20])
        for j,(lo,hi) in enumerate(((0,79),(100,106))):
            self.assertEqual(r["measurements"][j]["below_original_minimum"],sum(row[j]<lo for row in rows))
            self.assertEqual(r["measurements"][j]["above_original_maximum"],sum(row[j]>hi for row in rows))
        with self.assertRaisesRegex(ValueError,"explicitly"):
            self.check(locate=1)

    def test_cli_does_not_change_prediction_or_source(self):
        self.write(self.pred,["x","z"],[[0,106],[1,101],[80,107]])
        before=predict_numeric(self.bundle,self.pred)
        result=cli("check-numeric-input-range","--bundle",self.bundle,"--pool",self.pool,
                   "--csv",self.pred,"--locate")
        self.assertEqual(result.returncode,0,result.stderr)
        self.assertEqual(json.loads(result.stdout),self.check(locate=True))
        self.assertEqual(before,predict_numeric(self.bundle,self.pred))

    def test_stale_invalid_and_malformed_input_refused(self):
        self.write(self.pred,["x","z"],[[0,100]])
        data=self.pool.read_bytes()
        model=self.bundle/"numeric-model.joblib";original=model.read_bytes()
        with patch("joblib.load",side_effect=AssertionError("load")):
            self.pool.write_bytes(data.replace(b",7,",b",8,",1))
            with self.assertRaisesRegex(ValueError,"does not match"):
                self.check()
            self.pool.write_bytes(data)
            model.write_bytes(original+b"X")
            with self.assertRaisesRegex(ValueError,"fingerprint"):
                self.check()
            model.write_bytes(original)
            for header,rows,regex in [
                (["z","x"],[[100,0]],"measurement columns"),
                (["x","z"],[[1,"nan"]],"finite number"),
                (["x","z"],[[1]],"wrong field count"),
                (["x","z"],[],"no measurements")]:
                self.write(self.pred,header,rows)
                with self.assertRaisesRegex(ValueError,regex):
                    self.check()

    def test_measurement_export_uses_full_unanswered_source_not_only_filled_rows(self):
        candidate=self.root/"candidate.csv"
        answered=self.root/"answered.csv"
        rows=[r[:2]+["",r[3]] for r in self.rows]
        self.write(candidate,["x","z","answer","group"],rows)
        plan=plan_numeric_measurements(candidate,"answer",["x","z"],"group",17,8,4,4,acquisition="uniform")
        self.plan.write_text(json.dumps(plan))
        requested={r["data_record"]-1 for v in plan["partitions"].values() for r in v["record_locations"]}
        for i in requested:rows[i][2]=self.rows[i][2]
        self.write(answered,["x","z","answer","group"],rows)
        checked=check_measurement_answers(candidate,answered,self.plan)
        output=self.root/"measured"
        run_measurement_model(candidate,answered,self.plan,output,
                              confirmed_plan_sha256=checked["plan_sha256"],
                              confirmed_answered_sha256=checked["answered_csv_sha256"])
        self.write(self.pred,["x","z"],[[79,106],[80,106]])
        with patch("joblib.load",side_effect=AssertionError("load")):
            r=check_numeric_input_range(output,candidate,self.pred)
            self.assertEqual(r["original_source"],"full unanswered candidate table")
            self.assertEqual(r["records_outside_any_original_column_range"],1)
            with self.assertRaisesRegex(ValueError,"full unanswered"):
                check_numeric_input_range(output,answered,self.pred)
