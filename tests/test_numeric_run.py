import json
import hashlib
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import joblib
import numpy as np

from agentic_automl.numeric_trial import prepare_numeric
from agentic_automl.numeric_run import run_numeric, predict_numeric, metrics, check_numeric_model
from test_workflow import cli


class NumericRunTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.data = self.root / "numeric.csv"
        self.draft = self.root / "draft.json"
        self.output = self.root / "numeric-model"
        self.rows = [[i, 3*i+2, 999, i//8] for i in range(80)]
        self.save_draft()

    def save_draft(self):
        self.data.write_text("x,y,other,group\n"+"".join(",".join(map(str,r))+"\n" for r in self.rows))
        report,_,_,self.splits=prepare_numeric(self.data,"y",["x"],"group")
        self.draft.write_text(json.dumps(report))
        return report

    def test_train_export_reload_and_independent_error_recount(self):
        r=cli("run-numeric","--csv",self.data,"--draft",self.draft,"--budget",24,"--output",self.output)
        self.assertEqual(r.returncode,0,r.stderr)
        result=json.loads(r.stdout)
        self.assertEqual(result["training_labels"],24)
        self.assertEqual(result["selected_model"], min(result["validation"], key=lambda item: item["mae"])["model"])
        self.assertEqual(set(p.name for p in self.output.iterdir()),
                         {"numeric-model.joblib","numeric-manifest.json","split.npz","report.json"})
        saved = {p.name:p.read_bytes() for p in self.output.iterdir()}
        m=joblib.load(self.output/"numeric-model.joblib")["model"]
        with np.load(self.output/"split.npz",allow_pickle=False) as f:
            train, val, review=f["acquired"],f["validation"],f["review"]
        self.assertFalse(set(train)&set(val) or set(train)&set(review) or set(val)&set(review))
        self.assertEqual(len(train),24)
        expected=m.predict(np.array(review).reshape(-1,1))
        truth=3*review+2
        errors = expected-truth
        self.assertAlmostEqual(result["review"]["mae"],float(np.mean(abs(errors))))
        self.assertAlmostEqual(result["review"]["signed_mean_error"],float(np.mean(errors)))
        self.assertEqual(result["review"]["max_absolute_error"],float(np.max(abs(errors))))
        self.assertEqual(result["review"]["overestimates"],int(sum(errors > 0)))
        self.assertEqual(result["review"]["underestimates"],int(sum(errors < 0)))
        self.assertEqual(result["review"]["exact_matches"],int(sum(errors == 0)))
        self.assertEqual(sum(result["review"][k] for k in
                             ("overestimates","underestimates","exact_matches")),len(review))
        p=self.root/"unlabeled.csv";p.write_text("x\n"+"\n".join(map(str,review))+"\n")
        r=cli("predict-numeric","--bundle",self.output,"--csv",p,"--trust-local-model")
        self.assertEqual(r.returncode,0,r.stderr)
        np.testing.assert_array_equal(json.loads(r.stdout)["predictions"],expected)
        r=cli("predict-numeric","--bundle",self.output,"--csv",p)
        self.assertEqual(r.returncode,2)
        with self.assertRaisesRegex(ValueError,"already exists"):
            run_numeric(self.data,self.draft,24,self.output)
        self.assertEqual(saved,{p.name:p.read_bytes() for p in self.output.iterdir()})

    def test_review_changes_do_not_change_model_or_validation_selection(self):
        a=run_numeric(self.data,self.draft,24,self.output)
        previous=(self.output/"numeric-model.joblib").read_bytes()
        for i in self.splits[2]:
            self.rows[i][1] += 500
        self.save_draft()
        out=self.root/"second"
        b=run_numeric(self.data,self.draft,24,out)
        self.assertEqual(a["validation"],b["validation"])
        self.assertEqual(a["selected_model"],b["selected_model"])
        self.assertEqual(previous,(out/"numeric-model.joblib").read_bytes())
        self.assertNotEqual(a["review"],b["review"])

    def test_drift_invalid_budget_and_tampered_draft_fail_before_fit(self):
        good=self.data.read_bytes()
        with patch("agentic_automl.numeric_run.fit_menu",side_effect=AssertionError("fit")):
            self.data.write_bytes(good+b"\n")
            with self.assertRaisesRegex(ValueError,"changed|wrong field"):
                run_numeric(self.data,self.draft,24,self.output)
            self.data.write_bytes(good)
            with self.assertRaisesRegex(ValueError,"at least 8"):
                run_numeric(self.data,self.draft,7,self.output)
            draft=json.loads(self.draft.read_text())
            draft["split_sha256"]="0"*64
            self.draft.write_text(json.dumps(draft))
            with self.assertRaisesRegex(ValueError,"changed"):
                run_numeric(self.data,self.draft,24,self.output)
        self.assertFalse(self.output.exists())

    def test_tampered_model_version_or_wrong_columns_fail_before_load(self):
        run_numeric(self.data,self.draft,24,self.output)
        model=self.output/"numeric-model.joblib"
        manifest=self.output/"numeric-manifest.json"
        saved=model.read_bytes(); saved_m=manifest.read_bytes()
        csv=self.root/"pred.csv";csv.write_text("x\n2\n")
        with patch("joblib.load",side_effect=AssertionError("load")):
            model.write_bytes(saved+b"X")
            with self.assertRaisesRegex(ValueError,"fingerprint"):
                predict_numeric(self.output,csv)
            model.write_bytes(saved)
            bad=json.loads(saved_m);bad["dependencies"]["sklearn"]="wrong"
            manifest.write_text(json.dumps(bad))
            with self.assertRaisesRegex(ValueError,"versions differ"):
                predict_numeric(self.output,csv)
            manifest.write_bytes(saved_m)
            csv.write_text("other\n2\n")
            with self.assertRaisesRegex(ValueError,"measurement columns"):
                predict_numeric(self.output,csv)
            csv.write_text("x\ninf\n")
            with self.assertRaisesRegex(ValueError,"finite number"):
                predict_numeric(self.output,csv)

    def test_overflow_is_not_a_successful_score(self):
        for truth,pred in [([1e308],[-1e308]),([1e200],[0]),([0],[float("nan")])]:
            with self.assertRaisesRegex(ValueError,"too large|nonfinite"):
                metrics(truth,pred)
        with patch("agentic_automl.numeric_run.metrics",side_effect=ValueError("overflow")):
            with self.assertRaisesRegex(ValueError,"overflow"):
                run_numeric(self.data,self.draft,24,self.output)
        self.assertFalse(self.output.exists())

    def test_signed_review_profile_keeps_direction_and_magnitude(self):
        for pred, bias, maximum, counts in [
            ([2, 0, 1, 1], 0., 1., (1,1,2)),
            ([3, 4, 5, 6], 3.5, 5., (4,0,0)),
            ([-1, -2, -3, -4], -3.5, 5., (0,4,0)),
            ([1, 1, 1, 1], 0., 0., (0,0,4)),
        ]:
            with self.subTest(pred=pred):
                simple=metrics([1]*4,pred)
                profile=metrics([1]*4,pred,profile=True)
                self.assertEqual({k:profile[k] for k in simple},simple)
                self.assertEqual(profile["signed_mean_error"],bias)
                self.assertEqual(profile["max_absolute_error"],maximum)
                self.assertEqual(tuple(profile[k] for k in
                    ("overestimates","underestimates","exact_matches")),counts)
        self.assertEqual(metrics([-0.0],[0.0],profile=True)["exact_matches"],1)

    def test_wrong_shape_and_nonfinite_review_cannot_be_scored(self):
        for truth,pred in [([],[]),([1,2],[1]),([1,2],[[1],[2]]),([[1],[2]],[[1],[2]])]:
            with self.subTest(truth=truth,pred=pred), self.assertRaisesRegex(ValueError,"one numerical prediction"):
                metrics(truth,pred,profile=True)
        for truth,pred in [([float("inf")],[0]),([0],[float("-inf")]),([0],[float("nan")])]:
            with self.assertRaisesRegex(ValueError,"nonfinite"):
                metrics(truth,pred,profile=True)

    def test_review_limits_report_only_without_retraining_or_selection(self):
        original=run_numeric(self.data,self.draft,24,self.output)
        self.assertNotIn("review_acceptance",original)
        digest=(self.output/"numeric-model.joblib").read_bytes()
        for name,mean_limit,max_limit,expected in [
            ("both", original["review"]["mae"],original["review"]["max_absolute_error"],True),
            ("miss-one",original["review"]["mae"],0.,False),
            ("mean-only",0.,None,False),
        ]:
            with self.subTest(name=name):
                draft=prepare_numeric(self.data,"y",["x"],"group",
                                      max_mean_absolute_error=mean_limit,max_absolute_error=max_limit)[0]
                self.draft.write_text(json.dumps(draft))
                out=self.root/name
                result=run_numeric(self.data,self.draft,24,out)
                self.assertEqual(result["selected_model"],original["selected_model"])
                self.assertEqual(result["validation"],original["validation"])
                self.assertEqual(result["review"],original["review"])
                self.assertEqual((out/"numeric-model.joblib").read_bytes(),digest)
                self.assertEqual(result["review_acceptance"]["all_met"],expected)
                for key,limit in draft["review_limits"].items():
                    self.assertEqual(result["review_acceptance"]["checks"][key],
                                     {"maximum":limit,"observed":original["review"][key],
                                      "met":original["review"][key]<=limit})

    def test_bad_draft_limits_never_fit(self):
        original=json.loads(self.draft.read_text())
        for bad in ([],{},{"mae":None},{"max_absolute_error":-1},{"rmse":3},
                    {"mae":"2"},{"mae":True},{"mae":float("inf")}):
            self.draft.write_text(json.dumps({**original,"review_limits":bad}))
            with self.subTest(bad=bad), patch("agentic_automl.numeric_run.fit_menu",
                                               side_effect=AssertionError("fit")):
                with self.assertRaises(ValueError):
                    run_numeric(self.data,self.draft,24,self.output)
            self.assertFalse(self.output.exists())


    def review_table(self):
        review=self.root/"fresh.csv"
        review.write_text("group,irrelevant,y,x\n10,ignored,242,80\n11,ignored,245,81\n")
        return review

    def test_fresh_numeric_review_recounts_and_inherits_limits(self):
        draft=prepare_numeric(self.data,"y",["x"],"group",max_mean_absolute_error=0,
                              max_absolute_error=100)[0]
        self.draft.write_text(json.dumps(draft))
        run_numeric(self.data,self.draft,24,self.output)
        saved={p.name:p.read_bytes() for p in self.output.iterdir()}
        review=self.review_table()
        review_bytes=review.read_bytes()
        digest=hashlib.sha256(review_bytes).hexdigest()
        r=cli("check-numeric-model","--bundle",self.output,"--pool",self.data,
              "--csv",review,"--expected-csv-sha256",digest,"--trust-local-model")
        self.assertEqual(r.returncode,0,r.stderr)
        result=json.loads(r.stdout)
        self.assertEqual(result["review_records"],2)
        self.assertEqual(result["review_csv_sha256"],digest)
        self.assertEqual(result["original_csv_sha256"],draft["csv_sha256"])
        self.assertTrue(result["sample_groups_checked"])
        self.assertFalse(result["training_started"])
        m=joblib.load(self.output/"numeric-model.joblib")["model"]
        predicted=m.predict(np.array([[80],[81]]))
        error=predicted-np.array([242,245])
        self.assertAlmostEqual(result["review"]["mae"],float(np.mean(abs(error))))
        self.assertAlmostEqual(result["review"]["signed_mean_error"],float(np.mean(error)))
        self.assertEqual(result["review"]["max_absolute_error"],float(np.max(abs(error))))
        self.assertEqual(result["review_acceptance"]["all_met"],False)
        self.assertFalse(result["review_acceptance"]["checks"]["mae"]["met"])
        self.assertNotIn("ignored",json.dumps(result))
        r=cli("check-numeric-model","--bundle",self.output,"--pool",self.data,"--csv",review)
        self.assertEqual(r.returncode,2)
        self.assertEqual(saved,{p.name:p.read_bytes() for p in self.output.iterdir()})
        self.assertEqual(review.read_bytes(),review_bytes)

    def test_overlap_on_any_original_record_not_just_acquired_is_refused(self):
        run_numeric(self.data,self.draft,24,self.output)
        review=self.review_table()
        with np.load(self.output/"split.npz",allow_pickle=False) as f:
            unused=next(i for i in range(80) if i not in f["acquired"])
        with patch("joblib.load",side_effect=AssertionError("load")):
            review.write_text(f"x,y,group\n{unused},3,100\n")
            with self.assertRaisesRegex(ValueError,"1 matching measurements, 0 records"):
                check_numeric_model(self.output,self.data,review)
            review.write_text("x,y,group\n100,3, 0 \n")
            with self.assertRaisesRegex(ValueError,"0 matching measurements, 1 records"):
                check_numeric_model(self.output,self.data,review)
            review.write_text("x,y,group\n-0.0,3,100\n")
            with self.assertRaisesRegex(ValueError,"1 matching measurements"):
                check_numeric_model(self.output,self.data,review)

    def test_review_bad_schema_duplicate_answer_groups_and_fingerprint_never_load(self):
        run_numeric(self.data,self.draft,24,self.output)
        review=self.review_table()
        with patch("joblib.load",side_effect=AssertionError("load")):
            for content, error in [
                ("x,y\n80,1\n","saved measurement"),
                ("x,y,group\n80,nan,10\n","finite number"),
                ("x,y,group\n80,1, \n","must not be blank"),
                ("x,y,group\n80,1,10\n80.0,2,11\n","repeated measurements"),
            ]:
                review.write_text(content)
                with self.subTest(error=error), self.assertRaisesRegex(ValueError,error):
                    check_numeric_model(self.output,self.data,review)
            review=self.review_table()
            with self.assertRaisesRegex(ValueError,"changed since"):
                check_numeric_model(self.output,self.data,review,expected_csv_sha256="0"*64)
            with self.assertRaisesRegex(ValueError,"lowercase SHA-256"):
                check_numeric_model(self.output,self.data,review,expected_csv_sha256="bad")

    def test_wrong_original_or_tampered_model_not_loaded_for_review(self):
        run_numeric(self.data,self.draft,24,self.output)
        review=self.review_table()
        original=self.data.read_bytes()
        with patch("joblib.load",side_effect=AssertionError("load")):
            # Only an ignored field changes: must still match original bytes.
            self.data.write_bytes(original.replace(b",999,",b",998,",1))
            with self.assertRaisesRegex(ValueError,"original CSV does not match"):
                check_numeric_model(self.output,self.data,review)
            self.data.write_bytes(original)
            report=self.output/"report.json"
            report_bytes=report.read_bytes()
            changed=json.loads(report_bytes)
            changed["draft"]["group_column"]=None
            report.write_text(json.dumps(changed))
            with self.assertRaisesRegex(ValueError,"inconsistent numerical column roles"):
                check_numeric_model(self.output,self.data,review)
            report.write_bytes(report_bytes)
            m=self.output/"numeric-model.joblib"
            m.write_bytes(m.read_bytes()+b"X")
            with self.assertRaisesRegex(ValueError,"saved fingerprint"):
                check_numeric_model(self.output,self.data,review)

    def test_review_uses_checked_snapshot_if_file_changes_during_prediction(self):
        run_numeric(self.data,self.draft,24,self.output)
        review=self.review_table()
        original=review.read_bytes()
        digest=hashlib.sha256(original).hexdigest()
        expected=check_numeric_model(self.output,self.data,review,expected_csv_sha256=digest)
        from agentic_automl.numeric_run import _predict_rows
        def change_file(manifest, raw, rows):
            review.write_text("x,y,group\n0,1,0\n")
            return _predict_rows(manifest,raw,rows)
        with patch("agentic_automl.numeric_run._predict_rows",side_effect=change_file):
            actual=check_numeric_model(self.output,self.data,review,expected_csv_sha256=digest)
        self.assertEqual(actual,expected)
        self.assertNotEqual(review.read_bytes(),original)

    def test_ungrouped_review_explicitly_lacks_sample_id_check(self):
        draft=prepare_numeric(self.data,"y",["x"])[0]
        self.draft.write_text(json.dumps(draft))
        run_numeric(self.data,self.draft,24,self.output)
        review=self.review_table()
        result=check_numeric_model(self.output,self.data,review)
        self.assertFalse(result["sample_groups_checked"])
        self.assertNotIn("review_acceptance",result)
