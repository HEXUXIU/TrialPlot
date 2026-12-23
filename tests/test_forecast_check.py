from datetime import datetime,timedelta
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from agentic_automl.forecast_check import check_forecast_data
from test_workflow import cli


class ForecastAuditTest(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path=Path(self.tmp.name)/"series.csv"
        self.start=datetime(2026,1,1)
        self.times=[i for i in range(40) if i not in (3,19)]
        self.write()

    def label(self,i):
        return (self.start+timedelta(hours=i)).isoformat(timespec="minutes")+"Z"

    def write(self):
        self.path.write_text("time,answer,private\n"+"".join(
            f"{self.label(i)},{9000+i},secret\n" for i in self.times))

    def check(self,**kw):
        args=dict(time_basis="utc",step_minutes=60,validation_start=self.label(24),
                  review_start=self.label(32),lag_steps=[1,2])
        args.update(kw)
        return check_forecast_data(self.path,"time","answer",**args)

    def test_grid_gap_exact_lag_boundaries_read_only(self):
        before=self.path.read_bytes()
        r=self.check()
        self.assertEqual((r["records"],r["time_grid_slots"],r["unrecorded_slots"]), (38,40,2))
        self.assertEqual(r["adjacent_gaps"],2)
        self.assertEqual(r["largest_adjacent_gap_steps"],2)
        expected={"training_pool":[],"validation":[],"review":[]}
        for i in self.times:
            name="training_pool" if i<24 else "validation" if i<32 else "review"
            if i-1 in self.times and i-2 in self.times:
                expected[name].append(i)
        for name,part in r["partitions"].items():
            self.assertEqual(part["eligible_records"],len(expected[name]))
        self.assertEqual(r["eligible_records"],32)
        self.assertEqual(r["records_missing_any_lag"],6)
        self.assertEqual(r["csv_sha256"],hashlib.sha256(before).hexdigest())
        self.assertFalse(r["training_started"])
        self.assertNotIn("secret",json.dumps(r))
        self.assertNotIn("9000",json.dumps(r))
        args=("check-forecast-data","--csv",self.path,"--time-column","time","--target","answer",
              "--time-basis","utc","--step-minutes","60","--validation-start",self.label(24),
              "--review-start",self.label(32),"--lag-step","1","--lag-step","2")
        result=cli(*args)
        self.assertEqual(result.returncode,0,result.stderr)
        self.assertEqual(json.loads(result.stdout),r)
        self.assertEqual(self.path.read_bytes(),before)
        self.assertEqual(list(self.path.parent.iterdir()),[self.path])

    def test_unsorted_rows_allowed_but_values_never_decide_eligibility(self):
        a=self.check()
        old=self.path.read_text()
        self.path.write_text(old.replace(",9000,",",123456,"))
        b=self.check()
        self.assertEqual(a["eligible_partition_sha256"],b["eligible_partition_sha256"])
        self.assertNotEqual(a["csv_sha256"],b["csv_sha256"])
        self.times.reverse()
        self.write()
        c=self.check()
        self.assertEqual(a["partitions"],c["partitions"])
        self.assertEqual(c["source_order_descents"],37)
        self.assertNotEqual(a["eligible_partition_sha256"],c["eligible_partition_sha256"])

    def test_duplicate_off_grid_bad_time_mode_refused(self):
        before=self.path.read_text()
        for suffix,pattern in (
            (f"{self.label(0)},1,x\n","repeated time"),
            ("2026-01-01T12:30Z,1,x\n","do not align"),
            ("2026-01-01T03:00,1,x\n","without Z for local-label"),
            ("2026-02-30T01:00Z,1,x\n","valid date"),
            ("2026-01-01T03:00+08:00,1,x\n","with Z for utc"),
            (f"{self.label(3)},NaN,x\n","finite number"),
        ):
            with self.subTest(pattern=pattern):
                self.path.write_text(before+suffix)
                with self.assertRaisesRegex(ValueError,pattern):self.check()

    def test_zero_or_invalid_lags_and_missing_boundary_eligibility(self):
        r=self.check(lag_steps=[])
        self.assertEqual(r["records"],r["eligible_records"])
        for lags in ([0],[1,1],[-1],[True],[10001],list(range(1,18))):
            with self.assertRaises(ValueError):self.check(lag_steps=lags)
        r=self.check(lag_steps=[10000])
        self.assertEqual(r["eligible_records"],0)
        with self.assertRaisesRegex(ValueError,"within the observed time grid"):
            self.check(validation_start=self.label(-1))
        with self.assertRaisesRegex(ValueError,"validation must begin"):
            self.check(validation_start=self.label(32))

    def test_sparse_millennia_no_dense_allocation_local_label(self):
        self.path.write_text("time,answer\n0001-01-01T00:00,1\n5000-01-01T00:00,2\n9999-01-01T00:00,3\n")
        r=self.check(time_basis="local-label",step_minutes=1,
                     validation_start="5000-01-01T00:00",review_start="9999-01-01T00:00",lag_steps=[1])
        self.assertGreater(r["time_grid_slots"],5_000_000_000)
        self.assertEqual(r["records_missing_any_lag"],3)
        self.assertEqual(r["eligible_records"],0)

    def test_forecast_audit_cannot_start_ordinary_numeric_training(self):
        report=self.check()
        draft=self.path.parent/"forecast.json"
        draft.write_text(json.dumps(report))
        dest=self.path.parent/"model"
        r=cli("run-numeric","--csv",self.path,"--draft",draft,"--output",dest,"--budget","8")
        self.assertEqual(r.returncode,2,r.stderr)
        self.assertIn("use a saved check-numeric-target draft",r.stderr)
        self.assertFalse(dest.exists())

    def test_standard_library_only(self):
        code='''import sys
class BlockML:
    def find_spec(self,name,*args):
        if name.split(".")[0] in {"numpy","scipy","sklearn","joblib","pandas","threadpoolctl"}:
            raise AssertionError(name)
sys.meta_path.insert(0,BlockML())
def block(event,args):
    if event.startswith("socket."): raise AssertionError(event)
sys.addaudithook(block)
from agentic_automl.__main__ import main
main()
'''
        r=subprocess.run([sys.executable,"-c",code,"check-forecast-data","--csv",str(self.path),
                          "--time-column","time","--target","answer","--time-basis","utc","--step-minutes","60",
                          "--validation-start",self.label(24),"--review-start",self.label(32)],
                         capture_output=True,text=True,timeout=10)
        self.assertEqual(r.returncode,0,r.stderr)
        self.assertEqual(json.loads(r.stdout)["eligible_records"],38)
