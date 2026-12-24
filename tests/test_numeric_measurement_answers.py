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

    def test_new_review_uses_full_original_not_only_answered_rows(self):
        from agentic_automl.numeric_run import check_numeric_model
        out=self.candidate.parent/"model"
        self.train(out)
        review=self.candidate.parent/"new.csv"
        self.write(review,[[str(i),str(i%7),str(1000+i),f"new-{i}",""] for i in range(40,44)])
        a=check_numeric_model(out,self.candidate,review)
        self.assertEqual(a["original_source"],"full unanswered candidate table")
        self.assertEqual(a["original_records"],40)
        self.assertEqual(a["review_records"],4)
        self.assertFalse(a["training_started"])
        args=("check-numeric-model","--bundle",out,"--pool",self.candidate,
              "--csv",review,"--trust-local-model")
        cli_result=cli(*args)
        self.assertEqual(cli_result.returncode,0,cli_result.stderr)
        self.assertEqual(json.loads(cli_result.stdout),a)
        # A candidate that was never acquired still blocks overlap.
        i=next(i for i in range(40) if i not in self.wanted)
        with patch("joblib.load",side_effect=AssertionError("unexpected load")):
            with self.assertRaisesRegex(ValueError,"full unanswered candidate"):
                check_numeric_model(out,self.answered,review)
            self.write(review,[[str(i),str(i%7),"10","new",""]])
            with self.assertRaisesRegex(ValueError,"1 matching measurements"):
                check_numeric_model(out,self.candidate,review)
            self.write(review,[["100","8","10",self.rows[i][3],""]])
            with self.assertRaisesRegex(ValueError,"1 records in shared sample groups"):
                check_numeric_model(out,self.candidate,review)

    def test_pairwise_same_original_and_mixed_export(self):
        from agentic_automl.numeric_run import compare_numeric_models,run_numeric
        from agentic_automl.numeric_trial import prepare_numeric
        from agentic_automl.review_separation import _read_records
        out=self.candidate.parent/"model"
        self.train(out)
        second=self.candidate.parent/"second"
        self.train(second)
        review=self.candidate.parent/"new.csv"
        self.write(review,[[str(i),str(i%7),str(1000+i),f"new-{i}",""] for i in range(40,44)])
        with patch("agentic_automl.review_separation._read_records",wraps=_read_records) as spy:
            r=compare_numeric_models(out,second,self.candidate,self.candidate,review)
        self.assertEqual(spy.call_count,1)
        self.assertEqual(r["paired"]["equal_absolute_error"],4)
        self.assertEqual(r["first"]["original_source"],"full unanswered candidate table")
        # Ordinary complete-table export can be compared without changing old API.
        full=self.candidate.parent/"full.csv"
        self.write(full,[[row[0],row[1],str(1000+i),row[3],row[4]]
                         for i,row in enumerate(self.rows)])
        draft=full.with_suffix(".json")
        draft.write_text(json.dumps(prepare_numeric(full,"result",["x","z"],"group",17)[0]))
        third=self.candidate.parent/"third"
        run_numeric(full,draft,8,third)
        mixed=compare_numeric_models(out,third,self.candidate,full,review)
        self.assertEqual(mixed["first"]["original_source"],"full unanswered candidate table")
        self.assertNotIn("original_source",mixed["second"])
        self.assertEqual(sum(mixed["paired"][k] for k in ("first_closer","second_closer","equal_absolute_error")),4)

    def test_inconsistent_measurement_report_blocks_deserialization(self):
        from agentic_automl.numeric_run import check_numeric_model
        out=self.candidate.parent/"model"
        self.train(out)
        review=self.candidate.parent/"new.csv"
        self.write(review,[["80","2","9","new",""]])
        file=out/"report.json"
        original=file.read_bytes()
        with patch("joblib.load",side_effect=AssertionError("unexpected load")):
            for section,key,value in (("plan","candidate_records",1),("plan","group_column",None),
                                      ("checked_answers","total_missing_answers",1),
                                      ("checked_answers","candidate_csv_sha256","0"*64),
                                      ("plan","reserved_split_sha256","1"*64)):
                changed=json.loads(original)
                changed[section][key]=value
                file.write_text(json.dumps(changed))
                with self.assertRaises(ValueError):
                    check_numeric_model(out,self.candidate,review)

    def test_agreed_measurement_limits_do_not_change_choice_or_positions(self):
        from agentic_automl.numeric_run import check_numeric_model,compare_numeric_models
        root=self.candidate.parent
        original=json.loads(self.plan.read_text())
        plain=root/"plain"
        baseline=self.train(plain)
        self.assertNotIn("review_acceptance",baseline)
        baseline_bytes=(plain/"numeric-model.joblib").read_bytes()
        review=root/"new.csv"
        self.write(review,[["100","10","9999","new",""]])
        for i,(mean,maximum,expected) in enumerate([
                (baseline["review"]["mae"],baseline["review"]["max_absolute_error"],True),
                (0.,0.,False)]):
            planned=plan_numeric_measurements(self.candidate,"result",["x","z"],"group",17,8,4,4,
                                              acquisition="uniform",max_mean_absolute_error=mean,
                                              max_absolute_error=maximum)
            self.assertEqual(planned["partitions"],original["partitions"])
            self.assertEqual(planned["reserved_split_sha256"],original["reserved_split_sha256"])
            self.plan.write_text(json.dumps(planned))
            checked=self.check()
            self.assertEqual(checked["review_limits"],planned["review_limits"])
            self.assertFalse(checked["training_started"])
            out=root/f"test-limit-{i}"
            r=self.train(out)
            self.assertEqual(r["review"],baseline["review"])
            self.assertEqual(r["validation"],baseline["validation"])
            self.assertEqual(r["selected_model"],baseline["selected_model"])
            self.assertEqual((out/"numeric-model.joblib").read_bytes(),baseline_bytes)
            self.assertEqual((out/"split.npz").read_bytes(),(plain/"split.npz").read_bytes())
            self.assertEqual(r["review_acceptance"]["all_met"],expected)
            fresh=check_numeric_model(out,self.candidate,review)
            self.assertFalse(fresh["review_acceptance"]["all_met"])
            paired=compare_numeric_models(plain,out,self.candidate,self.candidate,review)
            self.assertNotIn("review_acceptance",paired["first"])
            self.assertEqual(paired["second"]["review_acceptance"]["checks"],fresh["review_acceptance"]["checks"])
            self.assertEqual(paired["paired"]["equal_absolute_error"],1)

    def test_bad_or_changed_measurement_limits_refuse_before_fit(self):
        original=json.loads(self.plan.read_text())
        old_check=self.check()
        out=self.candidate.parent/"model"
        with patch("agentic_automl.numeric_run.fit_menu",side_effect=AssertionError("fit")):
            for bad in ([],{},{"mae":None},{"max_absolute_error":-1},{"rmse":3},
                        {"mae":"2"},{"mae":True},{"mae":float("inf")},{"mae":float("nan")}):
                self.plan.write_text(json.dumps({**original,"review_limits":bad}))
                with self.subTest(bad=bad),self.assertRaises(ValueError):
                    self.train(out)
                self.assertFalse(out.exists())
            valid=plan_numeric_measurements(self.candidate,"result",["x","z"],"group",17,8,4,4,
                                            acquisition="uniform",max_mean_absolute_error=2.5)
            self.plan.write_text(json.dumps(valid))
            with self.assertRaisesRegex(ValueError,"changed"):
                self.train(out,old_check)
        self.assertFalse(out.exists())
        args=("plan-numeric-measurements","--csv",self.candidate,"--target","result",
              "--feature-column","x","--feature-column","z","--group-column","group",
              "--fit-answers","8","--validation-answers","4","--review-answers","4",
              "--acquisition","uniform","--max-mean-absolute-error","2.5")
        result=cli(*args)
        self.assertEqual(result.returncode,0,result.stderr)
        self.assertEqual(json.loads(result.stdout),valid)
        self.assertEqual(cli(*args,"--max-absolute-error","nan").returncode,2)

    def test_saved_measurement_limits_must_match_checked_plan(self):
        from agentic_automl.numeric_run import check_numeric_model
        plan=plan_numeric_measurements(self.candidate,"result",["x","z"],"group",17,8,4,4,
                                       acquisition="uniform",max_mean_absolute_error=2.5)
        self.plan.write_text(json.dumps(plan))
        out=self.candidate.parent/"model"
        self.train(out)
        review=self.candidate.parent/"new.csv"
        self.write(review,[["80","2","9","new",""]])
        file=out/"report.json"
        initial=json.loads(file.read_text())
        with patch("joblib.load",side_effect=AssertionError("load")):
            for case in ("changed","missing"):
                changed=json.loads(json.dumps(initial))
                if case=="changed":
                    changed["plan"]["review_limits"]["mae"]=100.
                else:
                    del changed["checked_answers"]["review_limits"]
                file.write_text(json.dumps(changed))
                with self.assertRaisesRegex(ValueError,"inconsistent plan or answer check"):
                    check_numeric_model(out,self.candidate,review)

    def test_worksheet_exact_requested_rows_without_roles_or_private_columns(self):
        from agentic_automl.numeric_measurement_plan import export_measurement_sheet
        root=self.candidate.parent
        out=root/"sheet"
        original=self.candidate.read_bytes()
        plan_sha=hashlib.sha256(self.plan.read_bytes()).hexdigest()
        with patch("agentic_automl.numeric_run.fit_menu",side_effect=AssertionError("fit")):
            r=export_measurement_sheet(self.candidate,self.plan,out,confirmed_plan_sha256=plan_sha)
        self.assertEqual(r["requested_answers"],16)
        self.assertFalse(r["training_started"])
        self.assertEqual(r["blank_sheet_sha256"],hashlib.sha256((out/"measurements.csv").read_bytes()).hexdigest())
        with (out/"measurements.csv").open(newline="") as f:
            rows=list(csv.reader(f))
        self.assertEqual(rows[0],["data_record","measurement: x","measurement: z","recorded answer: result"])
        self.assertEqual(rows[1:],[[str(i+1),str(i),str(i%7),""] for i in sorted(self.wanted)])
        self.assertNotIn("private-",(out/"measurements.csv").read_text())
        self.assertNotIn("private-",json.dumps(r))
        self.assertNotIn("validation",(out/"measurements.csv").read_text())
        self.assertEqual(original,self.candidate.read_bytes())
        self.assertEqual(json.loads((out/"sheet-manifest.json").read_text()),r)
        second=root/"second"
        result=cli("export-numeric-measurement-sheet","--candidate",self.candidate,"--plan",self.plan,
                   "--confirmed-plan-sha256",plan_sha,"--output",second)
        self.assertEqual(result.returncode,0,result.stderr)
        self.assertEqual(json.loads(result.stdout),r)
        for path in out.iterdir():
            self.assertEqual(path.read_bytes(),(second/path.name).read_bytes())

    def test_worksheet_refuses_stale_plan_and_does_not_replace_existing(self):
        from agentic_automl.numeric_measurement_plan import export_measurement_sheet
        out=self.candidate.parent/"sheet"
        sha=hashlib.sha256(self.plan.read_bytes()).hexdigest()
        self.plan.write_bytes(self.plan.read_bytes()+b"\n")
        with self.assertRaisesRegex(ValueError,"plan changed"):
            export_measurement_sheet(self.candidate,self.plan,out,confirmed_plan_sha256=sha)
        self.assertFalse(out.exists())
        out.mkdir()
        with self.assertRaisesRegex(ValueError,"already exists"):
            export_measurement_sheet(self.candidate,self.plan,out,confirmed_plan_sha256=sha)

    def test_worksheet_prefixed_headings_and_exact_embedded_cr(self):
        from agentic_automl.numeric_measurement_plan import export_measurement_sheet
        self.header=["=x","@z","-result","group","note"]
        self.rows=[["\r"+str(i),str(i%7),"",f"=private-{i//4}","private"] for i in range(40)]
        self.write(self.candidate,self.rows)
        plan=plan_numeric_measurements(self.candidate,"-result",["=x","@z"],"group",17,8,4,4,
                                       acquisition="uniform")
        self.plan.write_text(json.dumps(plan))
        out=self.candidate.parent/"sheet"
        export_measurement_sheet(self.candidate,self.plan,out,
                                 confirmed_plan_sha256=hashlib.sha256(self.plan.read_bytes()).hexdigest())
        with (out/"measurements.csv").open(newline="") as f:
            records=list(csv.reader(f))
        self.assertEqual(records[0],["data_record","measurement: =x","measurement: @z","recorded answer: -result"])
        for row in records[1:]:
            i=int(row[0])-1
            self.assertEqual(row[1:],[self.rows[i][0],self.rows[i][1],""])

    def make_filled_sheet(self):
        from agentic_automl.numeric_measurement_plan import export_measurement_sheet
        sha=hashlib.sha256(self.plan.read_bytes()).hexdigest()
        folder=self.candidate.parent/"sheet"
        receipt=export_measurement_sheet(self.candidate,self.plan,folder,confirmed_plan_sha256=sha)
        path=folder/"measurements.csv"
        with path.open(newline="") as f:
            header,*rows=csv.reader(f)
        for row in rows:
            row[-1]=str(1000+int(row[0])-1)
        return sha,receipt,path,header,rows

    def test_import_full_worksheet_exact_copy_and_checker(self):
        from agentic_automl.numeric_measurement_plan import import_measurement_sheet
        sha,export,path,header,rows=self.make_filled_sheet()
        self.write(path,rows,header)
        inputs=[self.candidate,self.plan,path,self.answered]
        originals={p:p.read_bytes() for p in inputs}
        out=self.candidate.parent/"imported"
        with patch("agentic_automl.numeric_run.fit_menu",side_effect=AssertionError("fit")), \
             patch("joblib.load",side_effect=AssertionError("load")):
            receipt=import_measurement_sheet(self.candidate,self.plan,path,out,confirmed_plan_sha256=sha)
        self.assertEqual(receipt["checked_answers"],self.check())
        self.assertEqual(receipt["blank_sheet_sha256"],export["blank_sheet_sha256"])
        self.assertEqual(receipt["filled_sheet_sha256"],hashlib.sha256(originals[path]).hexdigest())
        self.assertEqual((out/"answered.csv").read_bytes(),originals[self.answered])
        self.assertEqual(json.loads((out/"import-manifest.json").read_text()),receipt)
        self.assertNotIn("private-",json.dumps(receipt))
        self.assertEqual(originals,{p:p.read_bytes() for p in inputs})
        second=out.with_name("second")
        result=cli("import-numeric-measurement-sheet","--candidate",self.candidate,"--plan",self.plan,
                   "--sheet",path,"--confirmed-plan-sha256",sha,"--output",second)
        self.assertEqual(result.returncode,0,result.stderr)
        self.assertEqual(json.loads(result.stdout),receipt)
        for p in out.iterdir():
            self.assertEqual(p.read_bytes(),(second/p.name).read_bytes())

    def test_import_partial_and_preserve_unrequested_blank_whitespace(self):
        from agentic_automl.numeric_measurement_plan import import_measurement_sheet
        for i,r in enumerate(self.rows):
            r[2]=" \t";r[4]='private, "note"\r\nwith breaks'
        self.write(self.candidate,self.rows)
        p=plan_numeric_measurements(self.candidate,"result",["x","z"],"group",17,8,4,4,acquisition="uniform")
        self.plan.write_text(json.dumps(p))
        sha,_,path,header,rows=self.make_filled_sheet()
        missing={self.parts[k][0]+1 for k in self.parts}
        for row in rows:
            if int(row[0]) in missing:
                row[-1]=""
        self.write(path,rows,header)
        out=self.candidate.parent/"imported"
        r=import_measurement_sheet(self.candidate,self.plan,path,out,confirmed_plan_sha256=sha)
        self.assertEqual(r["checked_answers"]["total_missing_answers"],3)
        self.assertEqual(r["checked_answers"],check_measurement_answers(self.candidate,out/"answered.csv",self.plan))
        with (out/"answered.csv").open(newline="") as f:
            h,*actual=csv.reader(f)
        self.assertEqual(h,self.header)
        for i,row in enumerate(actual):
            expected=self.rows[i].copy()
            if i in self.wanted and i+1 not in missing:expected[2]=str(1000+i)
            self.assertEqual(row,expected)

    def test_import_refuses_changed_fields_order_shape_and_nonfinite(self):
        from agentic_automl.numeric_measurement_plan import import_measurement_sheet
        sha,_,path,header,rows=self.make_filled_sheet()
        out=self.candidate.parent/"imported"
        changed=rows[0].copy();changed[1]+="0"
        bad_answer=rows[0].copy();bad_answer[-1]="=1+2"
        bad_infinite=rows[0].copy();bad_infinite[-1]="1e999"
        for h,rs,regex in [
            (header[::-1],rows,"headings"),
            (header,rows[::-1],"record number or measurement"),
            (header,[rows[0]]+rows,"record number or measurement"),
            (header,rows[:-1],"exactly the requested"),
            (header,rows+[rows[-1]],"exactly the requested"),
            (header,[changed]+rows[1:],"record number or measurement"),
            (header,[rows[0][:-1]]+rows[1:],"record number or measurement"),
            (header,[bad_answer]+rows[1:],"finite number"),
            (header,[bad_infinite]+rows[1:],"finite number"),
        ]:
            self.write(path,rs,h)
            with self.assertRaisesRegex(ValueError,regex):
                import_measurement_sheet(self.candidate,self.plan,path,out,confirmed_plan_sha256=sha)
            self.assertFalse(out.exists())

    def test_import_stale_plan_and_existing_destination_refused(self):
        from agentic_automl.numeric_measurement_plan import import_measurement_sheet
        sha,_,path,header,rows=self.make_filled_sheet()
        self.write(path,rows,header)
        out=self.candidate.parent/"imported"
        self.plan.write_bytes(self.plan.read_bytes()+b"\n")
        with self.assertRaisesRegex(ValueError,"plan changed"):
            import_measurement_sheet(self.candidate,self.plan,path,out,confirmed_plan_sha256=sha)
        self.assertFalse(out.exists())
        out.mkdir()
        with self.assertRaisesRegex(ValueError,"already exists"):
            import_measurement_sheet(self.candidate,self.plan,path,out,confirmed_plan_sha256=sha)

    def test_import_only_uses_checked_snapshots(self):
        from agentic_automl import numeric_measurement_plan as m
        sha,_,path,header,rows=self.make_filled_sheet()
        self.write(path,rows,header)
        original=m._check_answered_snapshot
        # Changing files after verification cannot change the imported values.
        def mutate(raw,plan,plan_sha,changed):
            for p in (self.candidate,self.plan,path):p.write_bytes(b"changed after read")
            return original(raw,plan,plan_sha,changed)
        out=self.candidate.parent/"imported"
        with patch.object(m,"_check_answered_snapshot",side_effect=mutate):
            r=m.import_measurement_sheet(self.candidate,self.plan,path,out,confirmed_plan_sha256=sha)
        self.assertEqual(r["checked_answers"]["total_recorded_answers"],16)
        self.assertEqual((out/"answered.csv").read_bytes(),self.answered.read_bytes())

    def test_merge_works_in_either_order_and_preserves_same_answer_once(self):
        from agentic_automl.numeric_measurement_plan import import_measurement_sheet
        sha,_,path,header,rows=self.make_filled_sheet()
        later=self.candidate.parent/"later.csv"
        self.write(path,[[*row[:-1],row[-1] if i<=8 else ""] for i,row in enumerate(rows)],header)
        self.write(later,[[*row[:-1],row[-1] if i>=7 else ""] for i,row in enumerate(rows)],header)
        inputs={p:p.read_bytes() for p in (path,later,self.candidate,self.plan,self.answered)}
        out=self.candidate.parent/"merged"
        with patch("joblib.load",side_effect=AssertionError("load")), \
             patch("agentic_automl.numeric_run.fit_menu",side_effect=AssertionError("fit")):
            r=import_measurement_sheet(self.candidate,self.plan,path,out,confirmed_plan_sha256=sha,additional_sheets=[later])
        self.assertEqual(r["checked_answers"],self.check())
        self.assertEqual(r["identical_overlap_records"],2)
        self.assertEqual(r["supplied_sheet_count"],2)
        self.assertEqual(sorted(v["recorded_answers"] for v in r["unique_source_sheets"]),[9,9])
        self.assertEqual((out/"answered.csv").read_bytes(),inputs[self.answered])
        self.assertEqual(r["merged_sheet_sha256"],hashlib.sha256((out/"merged-measurements.csv").read_bytes()).hexdigest())
        self.assertNotIn("private-",json.dumps(r))
        self.assertEqual(inputs,{p:p.read_bytes() for p in inputs})
        second=out.with_name("reversed")
        cli_result=cli("import-numeric-measurement-sheet","--candidate",self.candidate,"--plan",self.plan,
                       "--sheet",later,"--sheet",path,"--confirmed-plan-sha256",sha,"--output",second)
        self.assertEqual(cli_result.returncode,0,cli_result.stderr)
        self.assertEqual(json.loads(cli_result.stdout),r)
        for p in out.iterdir():self.assertEqual(p.read_bytes(),(second/p.name).read_bytes())
        resumed=out.with_name("resumed")
        single=import_measurement_sheet(self.candidate,self.plan,out/"merged-measurements.csv",resumed,confirmed_plan_sha256=sha)
        self.assertEqual(single["checked_answers"],r["checked_answers"])

    def test_merge_conflict_does_not_overwrite_or_infer_numeric_equivalence(self):
        from agentic_automl.numeric_measurement_plan import import_measurement_sheet
        sha,_,path,header,rows=self.make_filled_sheet()
        later=self.candidate.parent/"later.csv"
        self.write(path,rows,header)
        out=self.candidate.parent/"merged"
        for value in ("99999",rows[0][-1]+".0",rows[0][-1]+" "):
            other=[r.copy() for r in rows]
            other[0][-1]=value
            self.write(later,other,header)
            before={p:p.read_bytes() for p in (path,later,self.candidate,self.plan)}
            for first,second in [(path,later),(later,path)]:
                with self.assertRaisesRegex(ValueError,f"disagree at original data record {rows[0][0]}") as error:
                    import_measurement_sheet(self.candidate,self.plan,first,out,confirmed_plan_sha256=sha,additional_sheets=[second])
                self.assertNotIn(value,str(error.exception))
                self.assertFalse(out.exists())
            self.assertEqual(before,{p:p.read_bytes() for p in before})

    def test_merge_duplicate_or_blank_worksheets_do_not_inflate_counts(self):
        from agentic_automl.numeric_measurement_plan import import_measurement_sheet
        sha,_,path,header,rows=self.make_filled_sheet()
        blank=self.candidate.parent/"blank.csv"
        duplicate=self.candidate.parent/"duplicate.csv"
        self.write(path,[[*r[:-1],r[-1] if i<5 else ""] for i,r in enumerate(rows)],header)
        self.write(blank,[[*r[:-1],""] for r in rows],header)
        duplicate.write_bytes(path.read_bytes())
        out=self.candidate.parent/"merged"
        r=import_measurement_sheet(self.candidate,self.plan,path,out,confirmed_plan_sha256=sha,additional_sheets=[duplicate,blank])
        self.assertEqual(r["supplied_sheet_count"],3)
        self.assertEqual(len(r["unique_source_sheets"]),2)
        self.assertEqual(r["identical_overlap_records"],0)
        self.assertEqual(r["checked_answers"]["total_recorded_answers"],5)
        self.assertEqual(r["checked_answers"]["total_missing_answers"],11)
        with self.assertRaisesRegex(ValueError,"missing"):
            run_measurement_model(self.candidate,out/"answered.csv",self.plan,out.with_name("not-trained"),
                                  confirmed_plan_sha256=sha,
                                  confirmed_answered_sha256=r["checked_answers"]["answered_csv_sha256"])
        self.assertFalse(out.with_name("not-trained").exists())

    def test_merge_validates_every_copy_and_bounds_count_before_writes(self):
        from agentic_automl.numeric_measurement_plan import import_measurement_sheet
        sha,_,path,header,rows=self.make_filled_sheet()
        self.write(path,rows,header)
        extra=self.candidate.parent/"extra.csv"
        out=self.candidate.parent/"merged"
        for rs,regex in [(rows[:-1],"exactly the requested"),
                         ([[*rows[0][:-1],"inf"]]+rows[1:],"finite number"),
                         ([[rows[0][0],"changed",*rows[0][2:]]]+rows[1:],"record number or measurement")]:
            self.write(extra,rs,header)
            with self.assertRaisesRegex(ValueError,regex):
                import_measurement_sheet(self.candidate,self.plan,path,out,confirmed_plan_sha256=sha,additional_sheets=[extra])
            self.assertFalse(out.exists())
        with self.assertRaisesRegex(ValueError,"at most eight"):
            import_measurement_sheet(self.candidate,self.plan,path,out,confirmed_plan_sha256=sha,additional_sheets=[extra]*8)
        self.assertFalse(out.exists())
