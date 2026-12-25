import hashlib
import json
import subprocess
import sys
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from agentic_automl.public_data import candidate,BIKE_TARGET,BIKE_TIME,_convert
from agentic_automl.public_trial import check_public_bundle,draft_public_trial,DERIVED_PINS
from agentic_automl.public_forecast import draft_public_forecast,run_public_forecast
from agentic_automl.source_review import draft_source_review
from datetime import datetime,timedelta

SOURCE="seoul-bike-hours"

def digest(b):
    return hashlib.sha256(b).hexdigest()

def fixture():
    # Short synthetic local series for checking the public handoff, not the real source.
    return (BIKE_TIME+","+BIKE_TARGET+"\n"+"".join(
        (datetime(2018,1,1)+timedelta(hours=i)).isoformat(timespec="minutes")+","+str(i%24)+"\n"
        for i in range(96))).encode()

class PublicForecastTest(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name);self.bundle=self.root/"data";self.bundle.mkdir()
        data=fixture();self.pin=digest(data)
        (self.bundle/"data.csv").write_bytes(data)
        self.record=dict(state="public_data_prepared",candidate=candidate(SOURCE,BIKE_TARGET),acquisition="verified_local_snapshot",
                    csv_file="data.csv",csv_sha256=self.pin,training_started=False,owner_review_required=True)
        self.write_record()
        self.patcher=patch.dict(DERIVED_PINS,{(SOURCE,BIKE_TARGET):self.pin});self.patcher.start();self.addCleanup(self.patcher.stop)

    def write_record(self):
        (self.bundle/"source-manifest.json").write_text(json.dumps(self.record))

    def draft(self,goal="Predict next observed count",**kw):
        args=dict(validation_start="2018-01-03T00:00",review_start="2018-01-04T00:00",lag_steps=[1,24],use_all_eligible_history=True)
        args.update(kw)
        return draft_public_forecast(self.bundle,goal,self.root/"trial",**args)

    def test_chronology_and_no_point_regression(self):
        draft=self.draft()
        a=draft["audit"]
        self.assertEqual(a["time_basis"],"local-label")
        self.assertEqual(a["step_minutes"],60)
        self.assertEqual(a["lag_steps"],[1,24])
        self.assertEqual([a["partitions"][x]["eligible_records"] for x in ("training_pool","validation","review")],[24,24,24])
        self.assertFalse(draft["training_started"])
        self.assertFalse((self.root/"trial").exists())
        with self.assertRaisesRegex(ValueError,"draft-public-forecast"):
            draft_public_trial(self.bundle,"not a point regression",12,self.root/"other")

    def test_confirmation_refuses_changed_goal_or_audit(self):
        d=self.draft();f=self.root/"draft.json";f.write_text(json.dumps(d))
        with patch("agentic_automl.forecast_run.run_forecast",side_effect=AssertionError("fit")):
            with self.assertRaisesRegex(ValueError,"draft changed"):
                run_public_forecast(self.bundle,f,confirmed_draft_sha256="0"*64)
            d["audit"]["lag_steps"]=[1]
            f.write_text(json.dumps(d))
            with self.assertRaisesRegex(ValueError,"audit changed"):
                run_public_forecast(self.bundle,f,confirmed_draft_sha256=digest(f.read_bytes()))
            self.assertFalse((self.root/"trial").exists())

    def test_explicit_rolling_history_required_and_goal_preserved(self):
        self.record["source_review_sha256"]=None
        review=draft_source_review("Predict next observed count",SOURCE,BIKE_TARGET,inputs="yes",answer="yes",evaluation="yes")
        b=json.dumps(review).encode();(self.bundle/"source-review.json").write_bytes(b)
        self.record["source_review_sha256"]=digest(b);self.write_record()
        self.assertEqual(self.draft()["goal"],review["goal"])
        with self.assertRaisesRegex(ValueError,"research idea differs"):
            self.draft("Predict latent demand next week")
        with self.assertRaisesRegex(ValueError,"explicitly choose"):
            self.draft(use_all_eligible_history=False)
        with self.assertRaisesRegex(ValueError,"eligible"):
            self.draft(lag_steps=[95])

    def test_fixed_source_csv_pin_and_no_overwrite(self):
        f=self.bundle/"data.csv";f.write_bytes(f.read_bytes()+b"\n")
        with self.assertRaisesRegex(ValueError,"pinned public CSV"):
            check_public_bundle(self.bundle)
        self.assertFalse((self.root/"trial").exists())

    def test_run_creates_readable_native_forecast_and_exact_draft(self):
        draft=self.draft();p=self.root/"draft.json";p.write_text(json.dumps(draft))
        result=run_public_forecast(self.bundle,p,confirmed_draft_sha256=digest(p.read_bytes()))
        out=self.root/"trial"
        self.assertEqual(result["state"],"public_forecast_exported")
        self.assertTrue(result["one_step_rolling"] and result["all_eligible_history_used"])
        self.assertEqual(result["report"]["review_records"],24)
        self.assertEqual((out/"public-forecast-draft.json").read_bytes(),p.read_bytes())
        self.assertEqual(digest((out/"model"/"report.json").read_bytes()),result["model_report_sha256"])
        self.assertTrue((out/"model"/"forecast-model.joblib").exists())


    def test_cli_requires_explicit_lag_or_calendar_choice(self):
        args=[sys.executable,"-m","agentic_automl","draft-public-forecast",
              "--bundle",str(self.root/"missing"),"--goal","next count",
              "--output",str(self.root/"trial"),"--validation-start","2018-01-03T00:00",
              "--review-start","2018-01-04T00:00","--use-all-eligible-history"]
        r=subprocess.run(args,capture_output=True,text=True)
        self.assertEqual(r.returncode,2)
        self.assertIn("--calendar-only",r.stderr)
        self.assertFalse((self.root/"trial").exists())
