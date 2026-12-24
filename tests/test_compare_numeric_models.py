import json
import hashlib
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from agentic_automl.numeric_trial import prepare_numeric
from agentic_automl.numeric_run import (
    run_numeric,compare_numeric_models,check_numeric_model,predict_numeric,_review_rows
)
from test_workflow import cli


class CompareNumericTest(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        root=Path(self.temp.name)
        self.a,self.b=root/"a",root/"b"
        self.pa,self.pb=root/"a.csv",root/"b.csv"
        self.review=root/"review.csv"
        self.predict=root/"predict.csv"
        for path,bundle,offset in ((self.pa,self.a,0),(self.pb,self.b,100)):
            rows=[(i,(2 if offset==0 else 3)*i+7,i//8) for i in range(offset,offset+80)]
            path.write_text("x,y,group\n"+"".join(",".join(map(str,r))+"\n" for r in rows))
            draft=path.with_suffix(".json")
            draft.write_text(json.dumps(prepare_numeric(path,"y",["x"],"group")[0]))
            run_numeric(path,draft,12,bundle)
        self.review.write_text("x,y,group\n200,400,30\n201,610,31\n202,500,32\n")
        self.predict.write_text("x\n200\n201\n202\n")

    def compare(self,**kw):
        return compare_numeric_models(self.a,self.b,self.pa,self.pb,self.review,**kw)

    def test_same_snapshot_pair_counts_and_reversal(self):
        before={p:p.read_bytes() for bundle in (self.a,self.b) for p in bundle.iterdir()}
        with patch("agentic_automl.numeric_run._review_rows",wraps=_review_rows) as reviewed:
            r=self.compare()
        self.assertEqual(reviewed.call_count,1)
        self.assertEqual(r["first"]["review"],check_numeric_model(self.a,self.pa,self.review)["review"])
        self.assertEqual(r["second"]["review"],check_numeric_model(self.b,self.pb,self.review)["review"])
        a=np.asarray(predict_numeric(self.a,self.predict)["predictions"])
        b=np.asarray(predict_numeric(self.b,self.predict)["predictions"])
        y=np.array([400,610,500])
        ea,eb=np.abs(a-y),np.abs(b-y)
        counts=[int((ea<eb).sum()),int((eb<ea).sum()),int((ea==eb).sum())]
        self.assertEqual([r["paired"][k] for k in ("first_closer","second_closer","equal_absolute_error")],counts)
        self.assertAlmostEqual(r["paired"]["mean_absolute_error_second_minus_first"],eb.mean()-ea.mean())
        reverse=compare_numeric_models(self.b,self.a,self.pb,self.pa,self.review)
        self.assertEqual(reverse["first"],r["second"])
        self.assertEqual(reverse["paired"]["first_closer"],counts[1])
        self.assertEqual(reverse["paired"]["second_closer"],counts[0])
        self.assertEqual(reverse["paired"]["mean_absolute_error_second_minus_first"],-r["paired"]["mean_absolute_error_second_minus_first"])
        from agentic_automl.review_separation import _read_records
        with patch("agentic_automl.review_separation._read_records",wraps=_read_records) as original:
            same=compare_numeric_models(self.a,self.a,self.pa,self.pa,self.review)
        self.assertEqual(original.call_count,1)
        self.assertEqual(same["paired"]["equal_absolute_error"],3)
        self.assertFalse(r["training_started"])
        self.assertEqual(before,{p:p.read_bytes() for p in before})

    def test_opt_in_locations_match_predictions_and_do_not_change_summary(self):
        original=self.compare()
        self.assertNotIn("record_locations",original)
        actual=self.compare(locate_differences=True)
        loc=actual.pop("record_locations")
        self.assertEqual(original,actual)
        a=np.asarray(predict_numeric(self.a,self.predict)["predictions"])
        b=np.asarray(predict_numeric(self.b,self.predict)["predictions"])
        ea,eb=np.abs(a-[400,610,500]),np.abs(b-[400,610,500])
        masks={"first_closer":ea<eb,"second_closer":eb<ea,"equal_absolute_error":ea==eb,
               "first_largest_absolute_error":ea==ea.max(),
               "second_largest_absolute_error":eb==eb.max()}
        for key,mask in masks.items():
            self.assertEqual(loc[key],{"count":int(mask.sum()),
                                       "first_record_numbers":(np.flatnonzero(mask)+1).tolist()})
        self.assertEqual(set(loc),set(masks)|{"record_numbering"})
        reversed_loc=compare_numeric_models(self.b,self.a,self.pb,self.pa,self.review,
                                            locate_differences=True)["record_locations"]
        self.assertEqual(loc["first_closer"],reversed_loc["second_closer"])
        self.assertEqual(loc["first_largest_absolute_error"],reversed_loc["second_largest_absolute_error"])

    def test_all_ties_are_counted_but_locations_bounded_in_record_order(self):
        # Embedded multiline text in an ignored column does not alter record numbering.
        self.review.write_text('x,y,group,note\n'+''.join(
            f'{200+i},400,30,"line 1\nline 2"\n' for i in range(25)))
        with patch("agentic_automl.numeric_run._predict_rows", return_value=np.full(25,401.)):
            out=self.compare(locate_differences=True)
        loc=out["record_locations"]
        for key in ("equal_absolute_error","first_largest_absolute_error","second_largest_absolute_error"):
            self.assertEqual(loc[key],{"count":25,"first_record_numbers":list(range(1,21))})
        for key in ("first_closer","second_closer"):
            self.assertEqual(loc[key],{"count":0,"first_record_numbers":[]})

    def test_locations_keep_explicit_repeated_records_and_require_boolean(self):
        self.review.write_text("x,y,group\n200,400,30\n200,410,30\n")
        with patch("joblib.load",side_effect=AssertionError("load")):
            with self.assertRaisesRegex(ValueError,"explicit"):
                self.compare(locate_differences=1)
            with self.assertRaisesRegex(ValueError,"repeated"):
                self.compare(locate_differences=True)
        with patch("agentic_automl.numeric_run._predict_rows",side_effect=[
                np.array([400.,400.]),np.array([410.,410.])]):
            loc=self.compare(locate_differences=True,keep_repeated_measurements=True)["record_locations"]
        self.assertEqual(loc["first_closer"]["first_record_numbers"],[1])
        self.assertEqual(loc["second_closer"]["first_record_numbers"],[2])
        self.assertEqual(loc["first_largest_absolute_error"]["first_record_numbers"],[2])

    def test_overlap_with_only_second_model_refuses_before_either_load(self):
        with patch("joblib.load",side_effect=AssertionError("load")):
            self.review.write_text("x,y,group\n110,400,30\n")
            with self.assertRaisesRegex(ValueError,"1 matching"):
                self.compare()
            self.review.write_text("x,y,group\n200,400,14\n")
            with self.assertRaisesRegex(ValueError,"1 records in shared"):
                self.compare()

    def test_wrong_original_or_second_model_refuses_before_load(self):
        with patch("joblib.load",side_effect=AssertionError("load")):
            with self.assertRaisesRegex(ValueError,"original CSV"):
                compare_numeric_models(self.a,self.b,self.pa,self.pa,self.review)
            with self.assertRaisesRegex(ValueError,"changed"):
                self.compare(expected_csv_sha256="0"*64)
            manifest=self.b/"numeric-manifest.json"
            old=manifest.read_bytes()
            m=json.loads(old)
            m["dependencies"]["sklearn"]="wrong"
            manifest.write_text(json.dumps(m))
            with self.assertRaisesRegex(ValueError,"dependency"):
                self.compare()
            manifest.write_bytes(old)
            model=self.b/"numeric-model.joblib"
            model.write_bytes(model.read_bytes()+b"X")
            with self.assertRaisesRegex(ValueError,"fingerprint"):
                self.compare()

    def test_repeated_review_must_be_explicit_and_counts_all(self):
        self.review.write_text("x,y,group\n200,400,30\n200,410,30\n")
        with patch("joblib.load",side_effect=AssertionError("load")):
            with self.assertRaisesRegex(ValueError,"repeated"):
                self.compare()
        r=self.compare(keep_repeated_measurements=True)
        self.assertEqual(r["review_records"],2)
        self.assertEqual(r["review_distinct_measurement_vectors"],1)
        self.assertEqual(sum(r["paired"][k] for k in ("first_closer","second_closer","equal_absolute_error")),2)

    def test_cli_requires_trust_and_exact_review(self):
        args=("compare-numeric-models","--first",self.a,"--second",self.b,
              "--first-pool",self.pa,"--second-pool",self.pb,"--csv",self.review,
              "--expected-csv-sha256",hashlib.sha256(self.review.read_bytes()).hexdigest())
        self.assertEqual(cli(*args).returncode,2)
        result=cli(*args,"--trust-local-models")
        self.assertEqual(result.returncode,0,result.stderr)
        self.assertEqual(json.loads(result.stdout),self.compare())
        located=cli(*args,"--trust-local-models","--locate-differences")
        self.assertEqual(located.returncode,0,located.stderr)
        self.assertEqual(json.loads(located.stdout),self.compare(locate_differences=True))

    def test_different_target_refused_before_load(self):
        pool=self.pa.with_name("other.csv")
        pool.write_text(self.pa.read_text().replace("x,y,group","x,other,group",1))
        draft=pool.with_suffix(".json")
        draft.write_text(json.dumps(prepare_numeric(pool,"other",["x"],"group")[0]))
        model=pool.with_suffix("")
        run_numeric(pool,draft,12,model)
        with patch("joblib.load",side_effect=AssertionError("load")):
            with self.assertRaisesRegex(ValueError,"same ordered measurements"):
                compare_numeric_models(self.a,model,self.pa,pool,self.review)
