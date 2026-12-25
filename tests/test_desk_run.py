import csv
import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from agentic_automl.desk_prepare import prepare_desk_public_data
from agentic_automl.desk_run import run_desk_trial
from agentic_automl.desk_source import save_desk_source
from agentic_automl.desk_trial import draft_desk_trial
from agentic_automl.idea_revision import record_revision
from agentic_automl.intent import draft_intent
from agentic_automl.public_data import SOURCES,RAISIN_FEATURES
from agentic_automl.public_trial import DERIVED_PINS


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


class DeskRunTest(unittest.TestCase):
    def setUp(self):
        self.t=tempfile.TemporaryDirectory()
        self.addCleanup(self.t.cleanup)
        self.p=Path(self.t.name)
        self.db=self.p/"desk"
        self.out=self.p/"out"
        self.bundle=self.p/"data"
        self.goal="Classify measured shapes"
        self.idea=json.dumps(draft_intent(self.goal,"category","table")).encode()
        self.rev=record_revision(self.db,self.idea,create=True,save_draft=True)["revision"]
        stream=io.StringIO(newline="")
        w=csv.writer(stream,lineterminator="\n")
        w.writerow([*RAISIN_FEATURES,"Class"])
        for i in range(80):
            w.writerow([i+k for k in range(7)]+["Kecimen" if i%2 else "Besni"])
        raw=stream.getvalue().encode()
        for patcher in (patch.dict(SOURCES,{"raisin":dict(SOURCES["raisin"],rows=80,
                                            bytes=len(raw),source_sha256=sha(raw))}),
                        patch.dict(DERIVED_PINS,{("raisin","Class"):sha(raw)})):
            patcher.start();self.addCleanup(patcher.stop)
        self.card=self.update()
        src=self.p/"source.csv";src.write_bytes(raw)
        prepare_desk_public_data(self.db,self.bundle,confirmed_revision=self.rev,
             confirmed_source_revision=self.card["source_revision"],source_file=src)
        self.draft=draft_desk_trial(self.db,self.bundle,self.out,expected_revision=self.rev,
             expected_source_revision=self.card["source_revision"],budget=20)
        self.plan=self.p/"plan.json";self.plan.write_text(json.dumps(self.draft),encoding="utf-8")
        self.pin=sha(self.plan.read_bytes())

    def update(self,old=None,**kw):
        opts=dict(expected_revision=self.rev,expected_source_revision=old,source="raisin",
                  target="Class",inputs="yes",answer="yes",evaluation="yes")
        opts.update(kw)
        return save_desk_source(self.db,**opts)["current_source"]

    def run_plan(self,pin=None):
        return run_desk_trial(self.db,self.plan,confirmed_draft_sha256=pin or self.pin)

    def fake_fit(self,goal,dataset,path,target,inner,budget,batch,seed,strategy,names,**checked):
        self.assertEqual((goal,target,budget,strategy),(self.goal,"Class",20,"critic"))
        inner.mkdir()
        (inner/"report.json").write_text("{}")
        return {"demo":True}

    def test_exact_explicit_confirmation_then_export_once_with_receipts(self):
        before=self.db.read_bytes()
        with patch("agentic_automl.core.run",side_effect=self.fake_fit) as fit:
            result=self.run_plan()
            self.assertEqual(result["state"],"desk_trial_exported")
            self.assertEqual(fit.call_count,1)
            with self.assertRaisesRegex(ValueError,"already exists"):
                self.run_plan()
            self.assertEqual(fit.call_count,1)
        self.assertEqual(self.plan.read_bytes(),(self.out/"desk-trial-draft.json").read_bytes())
        self.assertEqual(result["native_receipt_sha256"],sha((self.out/result["native_receipt_file"]).read_bytes()))
        self.assertEqual(result["model_report_sha256"],sha((self.out/"model"/"report.json").read_bytes()))
        self.assertEqual(result["confirmed_draft_sha256"],self.pin)
        self.assertEqual(before,self.db.read_bytes())

    def test_wrong_hash_and_tampering_refuse_before_fit(self):
        with patch("agentic_automl.core.run",side_effect=AssertionError("fit")):
            with self.assertRaisesRegex(ValueError,"proposal changed"):
                self.run_plan("0"*64)
            self.draft["native_draft"]["goal"]="tampered"
            self.plan.write_text(json.dumps(self.draft))
            with self.assertRaisesRegex(ValueError,"proposal changed"):
                self.run_plan(sha(self.plan.read_bytes()))
        self.assertFalse(self.out.exists())

    def test_old_source_and_changed_back_refuse_before_fit(self):
        old=self.card["source_revision"]
        different=self.update(old,evaluation="no")
        self.update(different["source_revision"])
        with patch("agentic_automl.core.run",side_effect=AssertionError("fit")):
            with self.assertRaisesRegex(ValueError,"source review changed"):
                self.run_plan()
        self.assertFalse(self.out.exists())

    def test_change_during_native_replay_refuses_at_start_check(self):
        from agentic_automl.public_trial import draft_public_trial
        def change(*a,**kw):
            native=draft_public_trial(*a,**kw)
            self.update(self.card["source_revision"],evaluation="no")
            return native
        with patch("agentic_automl.public_trial.draft_public_trial",side_effect=change), \
             patch("agentic_automl.core.run",side_effect=AssertionError("fit")):
            with self.assertRaisesRegex(ValueError,"no training started"):
                self.run_plan()
        self.assertFalse(self.out.exists())

    def test_change_during_fit_prevents_export_reports_training_may_have_run(self):
        def change(*a,**kw):
            result=self.fake_fit(*a,**kw)
            record_revision(self.db,self.idea+b"\n",save_draft=True,expected_revision=self.rev)
            return result
        with patch("agentic_automl.core.run",side_effect=change) as fit:
            with self.assertRaisesRegex(ValueError,"training may have run, no current desk result was published"):
                self.run_plan()
            self.assertEqual(fit.call_count,1)
        self.assertFalse(self.out.exists())
        self.assertFalse(any(x.name.startswith(".automl-") for x in self.p.iterdir()))
