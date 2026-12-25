import csv
from datetime import datetime,timedelta
import hashlib
import io
import json
from pathlib import Path
import sqlite3
import tempfile
import unittest
from unittest.mock import patch

from agentic_automl.desk_prepare import prepare_desk_public_data
from agentic_automl.desk_source import save_desk_source
from agentic_automl.desk_trial import draft_desk_trial,check_desk_trial
from agentic_automl.idea_revision import record_revision
from agentic_automl.intent import draft_intent
from agentic_automl.public_data import SOURCES,RAISIN_FEATURES,candidate,BIKE_TIME,BIKE_TARGET
from agentic_automl.public_trial import DERIVED_PINS,draft_public_trial
from agentic_automl.public_forecast import draft_public_forecast


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


class DeskTrialTest(unittest.TestCase):
    def setUp(self):
        self.t=tempfile.TemporaryDirectory()
        self.addCleanup(self.t.cleanup)
        self.p=Path(self.t.name)
        self.db=self.p/"desk.sqlite"
        self.bundle=self.p/"data"
        self.output=self.p/"model"
        self.goal="Classify measured raisin shapes"
        self.raw=json.dumps(draft_intent(self.goal,"category","table")).encode()
        self.rev=record_revision(self.db,self.raw,create=True,save_draft=True)["revision"]
        f=io.StringIO(newline="")
        w=csv.writer(f,lineterminator="\n")
        w.writerow([*RAISIN_FEATURES,"Class"])
        for i in range(80):
            w.writerow([i+k for k in range(7)]+["Kecimen" if i%2 else "Besni"])
        data=f.getvalue().encode()
        for patcher in (patch.dict(SOURCES,{"raisin":dict(SOURCES["raisin"],rows=80,
                                            bytes=len(data),source_sha256=sha(data))}),
                        patch.dict(DERIVED_PINS,{("raisin","Class"):sha(data)})):
            patcher.start();self.addCleanup(patcher.stop)
        self.card=self.source()
        src=self.p/"source.csv"
        src.write_bytes(data)
        prepare_desk_public_data(self.db,self.bundle,confirmed_revision=self.rev,
                                 confirmed_source_revision=self.card["source_revision"],source_file=src)

    def source(self,old=None,**kw):
        args=dict(expected_revision=self.rev,expected_source_revision=old,source="raisin",target="Class",
                  inputs="yes",answer="yes",evaluation="yes")
        args.update(kw)
        return save_desk_source(self.db,**args)["current_source"]

    def draft(self,**kw):
        args=dict(expected_revision=self.rev,expected_source_revision=self.card["source_revision"],budget=20)
        args.update(kw)
        return draft_desk_trial(self.db,self.bundle,self.output,**args)

    def test_exact_native_and_replay_no_training(self):
        before=self.db.read_bytes()
        d=self.draft()
        self.assertEqual(d["native_draft"],draft_public_trial(self.bundle,self.goal,20,self.output))
        p=self.p/"draft.json"
        p.write_text(json.dumps(d))
        r=check_desk_trial(self.db,p)
        self.assertEqual(r["draft_sha256"],sha(p.read_bytes()))
        self.assertFalse(r["training_permission"])
        self.assertEqual(before,self.db.read_bytes())
        self.assertFalse(self.output.exists())

    def test_budget_and_modality_require_explicit_valid_options(self):
        with self.assertRaisesRegex(ValueError,"budget"):
            self.draft(budget=None)
        with self.assertRaisesRegex(ValueError,"not forecast"):
            self.draft(lag_steps=[])
        with self.assertRaises(ValueError):
            self.draft(budget=90000)

    def test_tampered_envelope_refuses_even_with_valid_native(self):
        d=self.draft()
        p=self.p/"draft.json"
        for bad in ({**d,"training_permission":True},{**d,"kind":"wrong"},
                    {**d,"native_draft":{**d["native_draft"],"goal":"different"}}):
            p.write_text(json.dumps(bad))
            with self.assertRaises(ValueError):
                check_desk_trial(self.db,p)
        self.assertFalse(self.output.exists())

    def test_changed_source_and_reverted_card_refuse_old_proposal(self):
        d=self.draft()
        p=self.p/"draft.json"
        p.write_text(json.dumps(d))
        other=self.source(self.card["source_revision"],evaluation="no")
        reverted=self.source(other["source_revision"])
        self.assertEqual(reverted["review_sha256"],self.card["review_sha256"])
        with self.assertRaisesRegex(ValueError,"source review changed"):
            check_desk_trial(self.db,p)
        self.assertFalse(self.output.exists())

    def test_current_source_requires_reviewed_matching_bundle(self):
        f=self.bundle/"source-manifest.json"
        manifest=json.loads(f.read_bytes())
        manifest.pop("source_review_sha256")
        (self.bundle/"source-review.json").unlink()
        f.write_text(json.dumps(manifest))
        with self.assertRaisesRegex(ValueError,"not the current reviewed source"):
            self.draft()

    def test_idea_changed_during_native_draft_suppresses_old_plan(self):
        def change(*a,**kw):
            result=draft_public_trial(*a,**kw)
            record_revision(self.db,self.raw+b"\n",save_draft=True,expected_revision=self.rev)
            return result
        with patch("agentic_automl.desk_trial.draft_public_trial",side_effect=change):
            with self.assertRaisesRegex(ValueError,"idea changed"):
                self.draft()
        self.assertFalse(self.output.exists())


class DeskForecastTest(unittest.TestCase):
    def test_same_entrypoint_real_chronological_audit_not_point_budget(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td);db=p/"desk";bundle=p/"data";bundle.mkdir()
            goal="Predict the next observed hourly count"
            rev=record_revision(db,json.dumps(draft_intent(goal,"forecast","time-series",
                      forecast_horizon="next",past_observations="available")).encode(),
                      create=True,save_draft=True)["revision"]
            card=save_desk_source(db,expected_revision=rev,source="seoul-bike-hours",
                       target=BIKE_TARGET,inputs="yes",answer="yes",evaluation="yes")["current_source"]
            with sqlite3.connect(db) as c:
                review=c.execute("SELECT draft FROM trialplot_desk_source_v1 WHERE singleton=1").fetchone()[0]
            data=(BIKE_TIME+","+BIKE_TARGET+"\n"+"".join(
                 (datetime(2018,1,1)+timedelta(hours=i)).isoformat(timespec="minutes")+","+str(i%24)+"\n"
                 for i in range(96))).encode()
            (bundle/"data.csv").write_bytes(data)
            (bundle/"source-review.json").write_bytes(review)
            manifest=dict(state="public_data_prepared",candidate=candidate("seoul-bike-hours",BIKE_TARGET),
                 acquisition="verified_local_snapshot",csv_file="data.csv",csv_sha256=sha(data),
                 training_started=False,owner_review_required=True,source_review_sha256=sha(review))
            (bundle/"source-manifest.json").write_text(json.dumps(manifest))
            kw=dict(validation_start="2018-01-03T00:00",review_start="2018-01-04T00:00",
                    lag_steps=[1,24],use_all_eligible_history=True)
            def draft(**opts):
                return draft_desk_trial(db,bundle,p/"model",expected_revision=rev,
                  expected_source_revision=card["source_revision"],**{**kw,**opts})
            with patch.dict(DERIVED_PINS,{("seoul-bike-hours",BIKE_TARGET):sha(data)}):
                d=draft()
                self.assertEqual(d["native_draft"],draft_public_forecast(bundle,goal,p/"model",**kw))
                self.assertEqual(d["native_draft"]["audit"]["partitions"]["review"]["eligible_records"],24)
                f=p/"draft.json";f.write_text(json.dumps(d))
                self.assertEqual(check_desk_trial(db,f)["kind"],"rolling-forecast")
                with self.assertRaisesRegex(ValueError,"not a sampled answer budget"):
                    draft(budget=20)
                with self.assertRaisesRegex(ValueError,"choose validation"):
                    draft(lag_steps=None)
                self.assertFalse((p/"model").exists())
