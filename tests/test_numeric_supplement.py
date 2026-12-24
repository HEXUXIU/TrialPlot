import csv
import hashlib
import itertools
import json
import random
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from agentic_automl.numeric_supplement import _reserve_two_groups, plan_numeric_supplement
from agentic_automl.numeric_measurement_plan import export_measurement_sheet
from test_workflow import cli


class ReserveTest(unittest.TestCase):
    def test_capped_dynamic_program_matches_exhaustive_minimum(self):
        rng=random.Random(921)
        for _ in range(250):
            sizes=[rng.randint(1,9) for _ in range(rng.randint(1,8))]
            va,rb=rng.randint(1,13),rng.randint(1,13)
            brute=[]
            for assign in itertools.product(range(3),repeat=len(sizes)):
                a=sum(s for i,s in enumerate(sizes) if assign[i]==1)
                b=sum(s for i,s in enumerate(sizes) if assign[i]==2)
                if a>=va and b>=rb:brute.append(a+b)
            actual=_reserve_two_groups(sizes,va,rb)
            if not brute:
                self.assertIsNone(actual)
            else:
                self.assertIsNotNone(actual)
                a,b=actual
                self.assertFalse(set(a)&set(b))
                self.assertGreaterEqual(sum(sizes[i] for i in a),va)
                self.assertGreaterEqual(sum(sizes[i] for i in b),rb)
                self.assertEqual(sum(sizes[i] for i in (*a,*b)),min(brute))

    def test_same_capacity_bucket_does_not_change_feasibility(self):
        a,b=_reserve_two_groups([1]*20000,100,100)
        self.assertEqual((len(a),len(b)),(100,100))
        self.assertFalse(set(a)&set(b))
        self.assertIsNone(_reserve_two_groups([20],4,4))
        a,b=_reserve_two_groups([3,8,6,4],7,5)
        self.assertEqual(sum([3,8,6,4][i] for i in (*a,*b)),13)


class SupplementTest(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name);self.path=self.root/"mixed.csv"
        self.rows=[]
        for i,size in enumerate((6,6,3,4,7,8,9)):
            for j in range(size):
                n=len(self.rows)
                self.rows.append([n,str(n+100) if i<2 and j<4 else "",f"secret-{i}","ignored\nprivate"])
        self.write(self.rows)

    def write(self,rows):
        with self.path.open("w",newline="") as f:
            w=csv.writer(f);w.writerow(["x","answer","group","note"]);w.writerows(rows)

    def plan(self,fit=4,val=5,review=6,**kw):
        return plan_numeric_supplement(self.path,"answer",["x"],"group",17,fit,val,review,
                                       use_existing_for_fit=kw.get("consent",True))

    def test_proposal_uses_no_recorded_answers_for_review_and_keeps_groups_apart(self):
        before=self.path.read_bytes()
        with patch("agentic_automl.numeric_run.fit_menu",side_effect=AssertionError("fit")):
            r=self.plan()
            self.assertEqual(r,self.plan())
        self.assertEqual(r["existing_answers_for_fit"],8)
        self.assertEqual(r["total_proposed_fit_answers"],12)
        self.assertEqual(r["total_requested_new_answers"],15)
        self.assertEqual(r["minimum_reserved_selection_review_rows"],14)
        self.assertEqual(r["mixed_csv_sha256"],hashlib.sha256(before).hexdigest())
        groups={}
        for role,part in r["partitions"].items():
            records=[z["data_record"]-1 for z in part["record_locations"]]
            self.assertTrue(all(not self.rows[i][1] for i in records))
            groups[role]={self.rows[i][2] for i in records}
            self.assertEqual(len(records),part["requested_new_answers"])
            self.assertTrue(all(z["starting_file_line"]==2*z["data_record"] for z in part["record_locations"]))
        self.assertFalse(groups["validation"]&groups["review"])
        self.assertFalse(groups["fit"]&(groups["validation"]|groups["review"]))
        self.assertFalse({"secret-0","secret-1"}&(groups["validation"]|groups["review"]))
        self.assertNotIn("secret-",json.dumps(r))
        self.assertNotIn("ignored",json.dumps(r))
        self.assertFalse(r["training_started"])
        self.assertEqual(before,self.path.read_bytes())

    def test_answer_magnitudes_do_not_choose_groups(self):
        a=self.plan()
        for row in self.rows:
            if row[1]:row[1]=str(-float(row[1]))
        self.write(self.rows)
        b=self.plan()
        self.assertNotEqual(a["mixed_csv_sha256"],b["mixed_csv_sha256"])
        a.pop("mixed_csv_sha256");b.pop("mixed_csv_sha256")
        self.assertEqual(a,b)

    def test_invalid_budgets_and_none_or_all_answered(self):
        for args,kw,regex in [
            ((0,5,6),{"consent":False},"explicitly agree"),
            ((-1,4,4),{},"nonnegative"),((1,3,4),{},"at least four"),
            ((201,4,4),{},"at most 200"),((4,15,22),{},"exceeds blank"),
        ]:
            with self.assertRaisesRegex(ValueError,regex):
                self.plan(*args,**kw)
        self.write([[r[0],"",*r[2:]] for r in self.rows])
        with self.assertRaisesRegex(ValueError,"both recorded and blank"):self.plan()
        self.write([[r[0],"0",*r[2:]] for r in self.rows])
        with self.assertRaisesRegex(ValueError,"both recorded and blank"):self.plan()
        self.write([*self.rows,[self.rows[0][0],"", "different", ""]])
        with self.assertRaisesRegex(ValueError,"repeated measurements"):self.plan()

    def test_too_few_wholly_blank_groups_never_reuses_known_groups(self):
        self.write([[i,str(i) if i in (0,10) else "",f"g{i//10}",""] for i in range(30)])
        with self.assertRaisesRegex(ValueError,"no disjoint wholly unanswered"):
            self.plan(6,4,4)

    def test_cli_reviewed_proposal_not_accepted_by_blank_plan_import(self):
        args=("plan-numeric-supplement","--csv",self.path,"--target","answer","--feature-column","x",
              "--group-column","group","--fit-new-answers","4","--validation-new-answers","5","--review-new-answers","6")
        missing=cli(*args)
        self.assertEqual(missing.returncode,2)
        r=cli(*args,"--use-existing-for-fit")
        self.assertEqual(r.returncode,0,r.stderr)
        self.assertEqual(json.loads(r.stdout),self.plan())
        p=self.root/"draft.json";p.write_text(r.stdout)
        out=self.root/"worksheet"
        with self.assertRaisesRegex(ValueError,"original local numeric measurement plan"):
            export_measurement_sheet(self.path,p,out,confirmed_plan_sha256=hashlib.sha256(p.read_bytes()).hexdigest())
        self.assertFalse(out.exists())

    def _answer_fixture(self):
        plan=self.plan()
        p=self.root/"supplement.json";p.write_text(json.dumps(plan))
        out=self.root/"answers.csv"
        requested={k:[z["data_record"]-1 for z in v["record_locations"]]
                   for k,v in plan["partitions"].items()}
        def save(rows):
            with out.open("w",newline="") as f:
                w=csv.writer(f);w.writerow(["x","answer","group","note"]);w.writerows(rows)
        rows=[r.copy() for r in self.rows]
        for ids in requested.values():
            for i in ids:rows[i][1]="453.125"
        save(rows)
        return plan,p,out,requested,rows,save

    def test_partial_and_complete_answer_checks_and_no_writes(self):
        from agentic_automl.numeric_supplement import check_supplement_answers
        plan,p,out,requested,rows,save=self._answer_fixture()
        original=self.path.read_bytes();copy=out.read_bytes()
        with patch("agentic_automl.numeric_run.fit_menu",side_effect=AssertionError("fit")):
            report=check_supplement_answers(self.path,out,p)
            self.assertEqual(report,check_supplement_answers(self.path,out,p))
        self.assertEqual(report["state"],"numeric_supplement_checked")
        self.assertEqual(report["preserved_existing_fit_answers"],8)
        self.assertEqual(report["total_recorded_new_answers"],15)
        self.assertEqual(report["partitions"]["fit"]["prior_answers"],8)
        self.assertEqual(report["partitions"]["validation"]["prior_answers"],0)
        for private in ("453.125","secret-","ignored"):
            self.assertNotIn(private,json.dumps(report))
        self.assertEqual(copy,out.read_bytes());self.assertEqual(original,self.path.read_bytes())
        for ids in requested.values():rows[ids[0]][1]=""
        save(rows)
        r=cli("check-numeric-supplement-answers","--original",self.path,"--answered",out,"--plan",p)
        self.assertEqual(r.returncode,0,r.stderr)
        report=json.loads(r.stdout)
        self.assertEqual(report["state"],"numeric_supplement_incomplete")
        self.assertEqual(report["total_missing_new_answers"],3)
        self.assertFalse(report["training_started"])
        for role,ids in requested.items():
            self.assertEqual(report["partitions"][role]["missing_record_numbers"],[ids[0]+1])

    def test_rejects_changes_outside_plan_even_numerically_equal(self):
        from agentic_automl.numeric_supplement import check_supplement_answers
        _,p,out,requested,rows,save=self._answer_fixture()
        used=set().union(*map(set,requested.values()))
        untouched=next(i for i,r in enumerate(rows) if not r[1] and i not in used)
        for i,col,value,regex in [
            (0,1,"100.0","previously recorded answer"),
            (0,1,"","previously recorded answer"),
            (untouched,1,"0","outside the reviewed supplemental plan"),
            (untouched,1," ","outside the reviewed supplemental plan"),
            (requested["fit"][0],1,"NaN","finite"),
            (requested["review"][0],3,"changed","non-answer field"),
        ]:
            trial=[r.copy() for r in rows];trial[i][col]=value;save(trial)
            with self.assertRaisesRegex(ValueError,regex):
                check_supplement_answers(self.path,out,p)
        save(rows[:-1])
        with self.assertRaisesRegex(ValueError,"different number"):
            check_supplement_answers(self.path,out,p)
        save(rows[::-1])
        with self.assertRaisesRegex(ValueError,"non-answer field"):
            check_supplement_answers(self.path,out,p)

    def test_plan_replay_rejects_tampering_wrong_state_and_stale_original(self):
        from agentic_automl.numeric_supplement import check_supplement_answers
        plan,p,out,requested,rows,save=self._answer_fixture()
        for field,value in [("state","numeric_measurements_proposed_not_started"),
                            ("plan_version",True),("partitions",[]),("seed",18),
                            ("existing_answers_for_fit",9)]:
            p.write_text(json.dumps(dict(plan,**{field:value})))
            with self.assertRaisesRegex(ValueError,"supplemental"):
                check_supplement_answers(self.path,out,p)
        p.write_text(json.dumps(plan))
        self.rows[0][1]="999";self.write(self.rows)
        with self.assertRaisesRegex(ValueError,"original mixed CSV changed"):
            check_supplement_answers(self.path,out,p)

    def test_supplement_worksheet_merge_preserves_old_answers_and_original(self):
        from agentic_automl.numeric_supplement import export_supplement_sheet,import_supplement_sheet
        plan,p,out,requested,rows,save=self._answer_fixture()
        sha=hashlib.sha256(p.read_bytes()).hexdigest()
        original=self.path.read_bytes()
        export=self.root/"new-sheet"
        r=cli("export-numeric-supplement-sheet","--original",self.path,"--plan",p,
              "--confirmed-plan-sha256",sha,"--output",export)
        self.assertEqual(r.returncode,0,r.stderr)
        blank=(export/"measurements.csv").read_bytes()
        self.assertNotIn(b"private",blank);self.assertNotIn(b"secret-",blank)
        self.assertNotIn(b"validation",blank);self.assertNotIn(b"review",blank)
        with (export/"measurements.csv").open(newline="") as f:
            h,*records=csv.reader(f)
        self.assertEqual(len(records),15)
        self.assertEqual({int(row[0])-1 for row in records},set().union(*map(set,requested.values())))
        self.assertTrue(all(not row[-1] for row in records))
        self.assertEqual(json.loads(r.stdout)["preserved_existing_fit_answers"],8)
        def sheet(name,start,end,value="453.125"):
            f=self.root/name
            with f.open("w",newline="") as stream:
                w=csv.writer(stream);w.writerow(h)
                w.writerows([*row[:-1],value if start<=i<end else ""] for i,row in enumerate(records))
            return f
        a=sheet("a.csv",0,9);b=sheet("b.csv",6,len(records))
        first=self.root/"merged-a";second=self.root/"merged-b"
        result=import_supplement_sheet(self.path,p,a,first,confirmed_plan_sha256=sha,additional_sheets=(b,a))
        reverse=import_supplement_sheet(self.path,p,b,second,confirmed_plan_sha256=sha,additional_sheets=(a,a))
        self.assertEqual(result,reverse)
        self.assertEqual(result["identical_overlap_records"],3)
        self.assertEqual(len(result["unique_source_sheets"]),2)
        self.assertEqual(result["checked_answers"]["total_recorded_new_answers"],15)
        self.assertEqual((first/"answered.csv").read_bytes(),out.read_bytes())
        self.assertEqual((second/"merged-measurements.csv").read_bytes(),(first/"merged-measurements.csv").read_bytes())
        self.assertEqual(self.path.read_bytes(),original)
        self.assertEqual((export/"measurements.csv").read_bytes(),blank)
        self.assertFalse(result["training_started"])
        partial=self.root/"partial"
        r=cli("import-numeric-supplement-sheet","--original",self.path,"--plan",p,
              "--confirmed-plan-sha256",sha,"--sheet",a,"--output",partial)
        self.assertEqual(r.returncode,0,r.stderr)
        self.assertEqual(json.loads(r.stdout)["checked_answers"]["total_missing_new_answers"],6)
        conflict=sheet("conflict.csv",8,10,"453.1250")
        fresh=self.root/"conflict"
        with self.assertRaisesRegex(ValueError,"disagree"):
            import_supplement_sheet(self.path,p,a,fresh,confirmed_plan_sha256=sha,additional_sheets=(conflict,))
        self.assertFalse(fresh.exists())
        with self.assertRaisesRegex(ValueError,"plan changed"):
            export_supplement_sheet(self.path,p,fresh,confirmed_plan_sha256="wrong")
        self.assertFalse(fresh.exists())
        with self.assertRaisesRegex(ValueError,"at most eight"):
            import_supplement_sheet(self.path,p,a,fresh,confirmed_plan_sha256=sha,additional_sheets=(b,)*8)
        self.assertFalse(fresh.exists())

    def test_old_note_replays_but_unknown_note_fails(self):
        from agentic_automl.numeric_supplement import check_supplement_answers
        plan,p,out,requested,rows,save=self._answer_fixture()
        old=plan["note"].replace(
            "Use only the dedicated supplemental worksheet and answer-checking tools. This proposal itself authorizes neither collection nor fitting. ",
            "This proposal has no compatible supplemental worksheet or training runner yet. ")
        p.write_text(json.dumps(dict(plan,note=old)))
        self.assertEqual(check_supplement_answers(self.path,out,p)["state"],"numeric_supplement_checked")
        p.write_text(json.dumps(dict(plan,note="anything")))
        with self.assertRaisesRegex(ValueError,"does not match"):
            check_supplement_answers(self.path,out,p)

    def test_train_only_confirmed_roles_and_review_does_not_change_winner(self):
        from agentic_automl.numeric_supplement import check_supplement_answers,run_supplement_model
        import numpy as np
        plan,p,out,requested,rows,save=self._answer_fixture()
        checked=check_supplement_answers(self.path,out,p)
        kw={"confirmed_plan_sha256":checked["plan_sha256"],
            "confirmed_answered_sha256":checked["answered_csv_sha256"]}
        first=self.root/"model-a";second=self.root/"model-b"
        r=cli("run-numeric-supplement","--original",self.path,"--answered",out,"--plan",p,
              "--confirmed-plan-sha256",kw["confirmed_plan_sha256"],
              "--confirmed-answered-sha256",kw["confirmed_answered_sha256"],"--output",first)
        self.assertEqual(r.returncode,0,r.stderr)
        a=json.loads(r.stdout)
        self.assertEqual(a["state"],"numeric_supplement_model_exported")
        self.assertEqual((a["training_labels"],a["previous_training_labels"],a["new_training_labels"],
                          a["validation_labels"],a["review_labels"]),(12,8,4,5,6))
        with np.load(first/"split.npz",allow_pickle=False) as split:
            prior=[i for i,r in enumerate(self.rows) if r[1]]
            self.assertEqual(split["prior_fit"].tolist(),prior)
            self.assertEqual(split["acquired"].tolist(),sorted(prior+requested["fit"]))
            for role in ("validation","review"):self.assertEqual(split[role].tolist(),requested[role])
            self.assertFalse(set(split["acquired"]) & set(split["review"]))
        # Change only the reviewed answers, never fitting or selection.
        for i in requested["review"]:rows[i][1]="-999"
        save(rows)
        kw["confirmed_answered_sha256"]=hashlib.sha256(out.read_bytes()).hexdigest()
        b=run_supplement_model(self.path,out,p,second,**kw)
        self.assertEqual(a["selected_model"],b["selected_model"])
        self.assertEqual(a["validation"],b["validation"])
        self.assertNotEqual(a["review"],b["review"])
        self.assertEqual((first/"numeric-model.joblib").read_bytes(),(second/"numeric-model.joblib").read_bytes())
        new=self.root/"new.csv";new.write_text("x\n1\n3\n")
        # Use the ordinary local numeric predictor, not a supplemental-specific serializer.
        from agentic_automl.numeric_run import predict_numeric
        result=predict_numeric(first,new)
        self.assertEqual(len(result["predictions"]),2)

    def test_train_refuses_unconfirmed_partial_and_overwritten_old_before_fit(self):
        from agentic_automl.numeric_supplement import run_supplement_model
        plan,p,out,requested,rows,save=self._answer_fixture()
        sha=hashlib.sha256(p.read_bytes()).hexdigest()
        fresh=self.root/"refused"
        with patch("agentic_automl.numeric_run.fit_menu",side_effect=AssertionError("fit")):
            with self.assertRaisesRegex(ValueError,"changed"):
                run_supplement_model(self.path,out,p,fresh,confirmed_plan_sha256=sha,
                                     confirmed_answered_sha256="wrong")
            rows[requested["review"][0]][1]="";save(rows)
            with self.assertRaisesRegex(ValueError,"still missing"):
                run_supplement_model(self.path,out,p,fresh,confirmed_plan_sha256=sha,
                                     confirmed_answered_sha256=hashlib.sha256(out.read_bytes()).hexdigest())
            rows[0][1]="100.0";save(rows)
            with self.assertRaisesRegex(ValueError,"previously recorded"):
                run_supplement_model(self.path,out,p,fresh,confirmed_plan_sha256=sha,
                                     confirmed_answered_sha256=hashlib.sha256(out.read_bytes()).hexdigest())
        self.assertFalse(fresh.exists())

    def test_full_original_mixed_source_review_comparison_and_overlap(self):
        from agentic_automl.numeric_supplement import run_supplement_model
        from agentic_automl.numeric_run import check_numeric_model,compare_numeric_models,check_numeric_input_range
        from agentic_automl.review_separation import _read_records
        plan,p,out,requested,rows,save=self._answer_fixture()
        first=self.root/"model";review=self.root/"review.csv";new=self.root/"new.csv"
        run_supplement_model(self.path,out,p,first,
                             confirmed_plan_sha256=hashlib.sha256(p.read_bytes()).hexdigest(),
                             confirmed_answered_sha256=hashlib.sha256(out.read_bytes()).hexdigest())
        review.write_text("x,answer,group\n90,2,new-1\n91,3,new-2\n")
        actual=check_numeric_model(first,self.path,review)
        self.assertEqual(actual["original_records"],len(rows))
        self.assertEqual(actual["original_source"],"full original mixed table")
        with patch("agentic_automl.review_separation._read_records",wraps=_read_records) as read:
            pair=compare_numeric_models(first,first,self.path,self.path,review)
        self.assertEqual(read.call_count,1)
        self.assertEqual(pair["paired"]["equal_absolute_error"],2)
        self.assertEqual(pair["first"]["review"],actual["review"])
        self.assertEqual(pair["first"]["original_source"],"full original mixed table")
        new.write_text("x\n90\n2\n")
        with patch("joblib.load",side_effect=AssertionError("load")):
            range_result=check_numeric_input_range(first,self.path,new)
            self.assertEqual(range_result["original_source"],"full original mixed table")
            self.assertEqual(range_result["records_outside_any_original_column_range"],1)
            with self.assertRaisesRegex(ValueError,"full original mixed"):
                check_numeric_model(first,out,review)
            # An unmeasured unrequested record still blocks overlap.
            ignored=next(i for i,r in enumerate(rows) if not r[1])
            review.write_text(f"x,answer,group\n{ignored},2,new-1\n")
            with self.assertRaisesRegex(ValueError,"1 matching"):
                check_numeric_model(first,self.path,review)
            review.write_text(f"x,answer,group\n90,2,{rows[ignored][2]}\n")
            with self.assertRaisesRegex(ValueError,"1 records in shared"):
                compare_numeric_models(first,first,self.path,self.path,review)
        # Reject structural changes before deserializing even a trusted model.
        report=first/"report.json";raw=report.read_bytes()
        review.write_text("x,answer,group\n90,2,new-1\n")
        for mutate in (
            lambda x:x["checked_answers"].update(total_missing_new_answers=1),
            lambda x:x["checked_answers"].update(preserved_existing_fit_answers=True),
            lambda x:x["plan"]["partitions"]["validation"].update(record_locations=x["plan"]["partitions"]["review"]["record_locations"][:5]),
            lambda x:x.update(training_labels=13),
            lambda x:x["plan"].update(review_limits={"mae":1}),
            lambda x:x["checked_answers"]["partitions"]["fit"].update(prior_answers=0),
        ):
            content=json.loads(raw);mutate(content);report.write_text(json.dumps(content))
            with patch("joblib.load",side_effect=AssertionError("load")):
                with self.assertRaisesRegex(ValueError,"inconsistent plan"):
                    check_numeric_model(first,self.path,review)
        report.write_bytes(raw)
        self.assertEqual(check_numeric_model(first,self.path,review)["review_records"],1)
