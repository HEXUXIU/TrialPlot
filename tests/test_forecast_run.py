from datetime import datetime,timedelta
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import joblib
import numpy as np

from agentic_automl.forecast_check import check_forecast_data
from agentic_automl.forecast_run import run_forecast,predict_forecast,_features
from test_workflow import cli


class ForecastRunTest(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name)
        self.source=self.root/"hourly.csv"
        self.audit=self.root/"audit.json"
        self.bundle=self.root/"forecast"
        self.start=datetime(2026,1,1)
        self.labels={i:10+i%24+2*(i//24) for i in range(96) if i!=13}
        self.save()

    def label(self,i):
        return (self.start+timedelta(hours=i)).isoformat(timespec="minutes")+"Z"

    def save(self,lags=(1,24)):
        self.source.write_text("time,value,ignore\n"+"".join(
            f"{self.label(i)},{y},secret\n" for i,y in self.labels.items()))
        report=check_forecast_data(self.source,"time","value",time_basis="utc",step_minutes=60,
                                   validation_start=self.label(60),review_start=self.label(78),lag_steps=lags)
        self.audit.write_text(json.dumps(report))
        return report

    def test_export_and_predict_with_real_history(self):
        a=json.loads(self.audit.read_text())
        r=cli("run-forecast","--csv",self.source,"--audit",self.audit,"--output",self.bundle,
              "--use-all-eligible-history")
        self.assertEqual(r.returncode,0,r.stderr)
        result=json.loads(r.stdout)
        self.assertEqual(result["audit"],a)
        self.assertEqual(result["training_records"],a["partitions"]["training_pool"]["eligible_records"])
        self.assertEqual(result["selected_model"],min(result["validation"],key=lambda x:x["mae"])["model"])
        self.assertEqual(set(p.name for p in self.bundle.iterdir()),
                        {"forecast-model.joblib","forecast-manifest.json","report.json","split.npz"})
        with np.load(self.bundle/"split.npz",allow_pickle=False) as part:
            rawtimes=list(self.labels)
            for key,(lo,hi) in {"training_pool":(0,60),"validation":(60,78),"review":(78,96)}.items():
                expected=[idx for idx,i in enumerate(rawtimes)
                          if lo<=i<hi and i-1 in self.labels and i-24 in self.labels]
                self.assertEqual(part[key].tolist(),expected)
        payload=joblib.load(self.bundle/"forecast-model.joblib")
        from agentic_automl.forecast_check import _minute_label
        t=_minute_label(self.label(96),"utc")
        expected=float(payload["model"].predict([_features(t,{t-60:self.labels[95],t-1440:self.labels[72]},60,[1,24])])[0])
        saved={p.name:p.read_bytes() for p in self.bundle.iterdir()}
        history=self.root/"prior.csv"
        history.write_text(f"time,value\n{self.label(95)},{self.labels[95]}\n{self.label(72)},{self.labels[72]}\n")
        r=cli("predict-forecast","--bundle",self.bundle,"--at",self.label(96),"--history",history,"--trust-local-model")
        self.assertEqual(r.returncode,0,r.stderr)
        self.assertEqual(json.loads(r.stdout)["prediction"],expected)
        self.assertEqual(saved,{p.name:p.read_bytes() for p in self.bundle.iterdir()})
        r=cli("predict-forecast","--bundle",self.bundle,"--at",self.label(96),"--history",history)
        self.assertEqual(r.returncode,2)

    def test_review_answers_do_not_change_fit_or_recipe(self):
        first=run_forecast(self.source,self.audit,self.bundle)
        raw=(self.bundle/"forecast-model.joblib").read_bytes()
        for i in self.labels:
            if i>=78:self.labels[i]+=1000
        self.save()
        other=self.root/"other"
        second=run_forecast(self.source,self.audit,other)
        self.assertEqual(first["validation"],second["validation"])
        self.assertEqual(first["selected_model"],second["selected_model"])
        self.assertEqual(raw,(other/"forecast-model.joblib").read_bytes())
        self.assertNotEqual(first["review"],second["review"])

    def test_bad_audit_drift_or_empty_partition_never_fit(self):
        saved=self.source.read_text()
        with patch("agentic_automl.forecast_run.fit_menu",side_effect=AssertionError("fit")):
            self.source.write_text(saved.replace("secret","new",1))
            with self.assertRaisesRegex(ValueError,"changed since the audit"):
                run_forecast(self.source,self.audit,self.bundle)
            self.source.write_text(saved)
            a=json.loads(self.audit.read_text())
            a["eligible_partition_sha256"]="0"*64
            self.audit.write_text(json.dumps(a))
            with self.assertRaisesRegex(ValueError,"changed since the audit"):
                run_forecast(self.source,self.audit,self.bundle)
            self.save(lags=[1000])
            with self.assertRaisesRegex(ValueError,"8/4/4"):
                run_forecast(self.source,self.audit,self.bundle)
        self.assertFalse(self.bundle.exists())

    def test_missing_future_offgrid_and_tampered_model_refuse_before_loading(self):
        run_forecast(self.source,self.audit,self.bundle)
        history=self.root/"history.csv"
        good=f"time,value\n{self.label(95)},12\n{self.label(72)},20\n"
        history.write_text(good)
        with patch("joblib.load",side_effect=AssertionError("load")):
            with self.assertRaisesRegex(ValueError,"after the saved audit"):
                predict_forecast(self.bundle,self.label(95),history)
            with self.assertRaisesRegex(ValueError,"same time grid"):
                predict_forecast(self.bundle,self.label(96).replace(":00Z",":30Z"),history)
            with self.assertRaisesRegex(ValueError,"supply actual"):
                predict_forecast(self.bundle,self.label(96))
            history.write_text(f"time,value\n{self.label(95)},12\n")
            with self.assertRaisesRegex(ValueError,"lacks"):
                predict_forecast(self.bundle,self.label(96),history)
            history.write_text(good+f"{self.label(96)},100\n")
            with self.assertRaisesRegex(ValueError,"earlier time"):
                predict_forecast(self.bundle,self.label(96),history)
            history.write_text(good)
            p=self.bundle/"forecast-model.joblib"
            raw=p.read_bytes()
            p.write_bytes(raw+b"changed")
            with self.assertRaisesRegex(ValueError,"saved fingerprint"):
                predict_forecast(self.bundle,self.label(96),history)
            p.write_bytes(raw)
            manifest=self.bundle/"forecast-manifest.json"
            a=json.loads(manifest.read_text())
            a["dependencies"]["sklearn"]="wrong"
            manifest.write_text(json.dumps(a))
            with self.assertRaisesRegex(ValueError,"versions differ"):
                predict_forecast(self.bundle,self.label(96),history)

    def test_calendar_only_needs_no_history_and_no_overwrite(self):
        self.save(lags=[])
        run_forecast(self.source,self.audit,self.bundle)
        r=predict_forecast(self.bundle,self.label(96))
        self.assertIsNone(r["history_sha256"])
        self.assertTrue(np.isfinite(r["prediction"]))
        with self.assertRaisesRegex(ValueError,"does not require"):
            predict_forecast(self.bundle,self.label(96),self.source)
        with self.assertRaisesRegex(ValueError,"already exists"):
            run_forecast(self.source,self.audit,self.bundle)
        r=cli("run-forecast","--csv",self.source,"--audit",self.audit,"--output",self.root/"new")
        self.assertEqual(r.returncode,2)
        self.assertFalse((self.root/"new").exists())

    def test_later_review_checks_every_record_with_actual_earlier_answers(self):
        from agentic_automl.forecast_run import check_forecast_model
        from agentic_automl.forecast_check import _minute_label
        from agentic_automl.numeric_run import metrics
        run_forecast(self.source,self.audit,self.bundle)
        new=self.root/"new.csv"
        later={i:100+i%5 for i in range(96,108)}
        new.write_text("time,value\n"+"".join(f"{self.label(i)},{y}\n" for i,y in reversed(list(later.items()))))
        saved={p.name:p.read_bytes() for p in self.bundle.iterdir()}
        payload=joblib.load(self.bundle/"forecast-model.joblib")
        actual={**self.labels,**later}
        points=[_minute_label(self.label(i),"utc") for i in later]
        past={_minute_label(self.label(i),"utc"):y for i,y in actual.items()}
        expected=metrics(list(later.values()),payload["model"].predict(
            [_features(t,past,60,[1,24]) for t in points]),profile=True)
        with patch("agentic_automl.forecast_run.fit_menu",side_effect=AssertionError("fit")):
            result=check_forecast_model(self.bundle,self.source,new)
        self.assertEqual(result["review"],expected)
        self.assertEqual(result["review_records"],12)
        self.assertEqual(result["unrecorded_slots_between_audit_end_and_review_end"],0)
        r=cli("check-forecast-model","--bundle",self.bundle,"--original",self.source,"--csv",new,
              "--trust-local-model")
        self.assertEqual(r.returncode,0,r.stderr)
        self.assertEqual(json.loads(r.stdout),result)
        self.assertEqual(saved,{p.name:p.read_bytes() for p in self.bundle.iterdir()})
        self.assertEqual(cli("check-forecast-model","--bundle",self.bundle,"--original",self.source,
                             "--csv",new).returncode,2)

    def test_later_review_rejects_missing_history_overlap_drift_before_load(self):
        from agentic_automl.forecast_run import check_forecast_model
        run_forecast(self.source,self.audit,self.bundle)
        new=self.root/"new.csv"
        def write(indices):
            new.write_text("time,value\n"+"".join(f"{self.label(i)},12\n" for i in indices))
        with patch("joblib.load",side_effect=AssertionError("load")):
            write(range(95,100))
            with self.assertRaisesRegex(ValueError,"after the saved audit"):
                check_forecast_model(self.bundle,self.source,new)
            write([97,98,99,100])
            with self.assertRaisesRegex(ValueError,"1 of 4"):
                check_forecast_model(self.bundle,self.source,new)
            write([96,97,98])
            with self.assertRaisesRegex(ValueError,"at least four"):
                check_forecast_model(self.bundle,self.source,new)
            write([96,97,98,99])
            text=new.read_text().replace(":00Z",":30Z",1)
            new.write_text(text)
            with self.assertRaisesRegex(ValueError,"same time grid"):
                check_forecast_model(self.bundle,self.source,new)
            write([96,97,98,99])
            src=self.source.read_text()
            self.source.write_text(src.replace("secret","changed",1))
            with self.assertRaisesRegex(ValueError,"original CSV"):
                check_forecast_model(self.bundle,self.source,new)
            self.source.write_text(src)
            p=self.bundle/"report.json"
            raw=p.read_bytes()
            report=json.loads(raw)
            report["audit"]["csv_sha256"]="0"*64
            p.write_text(json.dumps(report))
            with self.assertRaisesRegex(ValueError,"matching export"):
                check_forecast_model(self.bundle,self.source,new)
            p.write_bytes(raw)
            m=self.bundle/"forecast-manifest.json"
            manifest=json.loads(m.read_text())
            del manifest["audit_sha256"]
            m.write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ValueError,"older unfingerprinted"):
                check_forecast_model(self.bundle,self.source,new)

    def test_calendar_only_later_review_counts_unrecorded_slots(self):
        from agentic_automl.forecast_run import check_forecast_model
        self.save(lags=[])
        run_forecast(self.source,self.audit,self.bundle)
        new=self.root/"new.csv"
        new.write_text("time,value\n"+"".join(f"{self.label(i)},12\n" for i in [97,99,100,101]))
        result=check_forecast_model(self.bundle,self.source,new)
        self.assertEqual(result["review_records"],4)
        self.assertEqual(result["unrecorded_slots_between_audit_end_and_review_end"],2)
        self.assertEqual(result["past_label_reference_review"],{})
        # Earlier unbound manifests can still do the original one-time prediction.
        m=self.bundle/"forecast-manifest.json"
        manifest=json.loads(m.read_text())
        del manifest["audit_sha256"]
        m.write_text(json.dumps(manifest))
        self.assertTrue(np.isfinite(predict_forecast(self.bundle,self.label(96))["prediction"]))
