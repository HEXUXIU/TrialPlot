import csv
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from agentic_automl.text_check import check_text_data
from agentic_automl.text_trial import prepare_text_trial
from agentic_automl.text_run import run_text, predict_text, _recipes


class TextRunTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.path = self.root/"data.csv"
        self.draft = self.root/"draft.json"
        self.bundle = self.root/"bundle"
        self.rows = [(f"{'joy' if label == 'yes' else 'gloom'} {src} item{n}", label, src)
                     for src in ("prep", "review") for label in ("yes", "no") for n in range(20)]

    def prepare(self, rows=None, policy="normalized"):
        with self.path.open("w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerows([("text", "label", "source"), *(self.rows if rows is None else rows)])
        audit = check_text_data(self.path,"text","label",source_column="source",review_source="review",text_policy=policy)
        draft, records, parts, exclusions = prepare_text_trial(self.path,audit,validation_per_category=3)
        self.draft.write_text(json.dumps(draft))
        return records, parts

    def test_training_vocabulary_and_review_counts(self):
        import joblib
        import numpy as np
        records, parts = self.prepare()
        report = run_text(self.path,self.draft,self.bundle,8)
        self.assertEqual([report[k] for k in ("training_records","validation_records","review_records")],[16,6,40])
        self.assertEqual(report["review"]["balanced_accuracy"],1)
        self.assertEqual(report["constant_answer_reference_review"]["balanced_accuracy"],.5)
        split = np.load(self.bundle/"split.npz",allow_pickle=False)
        self.assertTrue(set(split["acquired"]) <= set(parts["training_pool"]))
        self.assertEqual(set(split["review"]),set(parts["review"]))
        self.assertEqual(len(split["acquired"]),16)
        model = joblib.load(self.bundle/"text-model.joblib")["model"]
        v = model.steps[0][1]
        train_texts = [records[i][1] for i in split["acquired"]]
        self.assertEqual(v.vocabulary_,v.__class__(**v.get_params()).fit(train_texts).vocabulary_)
        self.assertNotIn("review",v.vocabulary_)
        self.assertNotIn("joy prep item",json.dumps(report))
        self.assertNotIn('"yes"',json.dumps(report))
        self.assertEqual(set(p.name for p in self.bundle.iterdir()), {"text-model.joblib","text-manifest.json","report.json","split.npz"})
        new = self.root/"new.csv"
        new.write_text("text\nJOY\ngloom\n",encoding="utf-8")
        self.assertEqual(predict_text(self.bundle,new)["predictions"],["yes","no"])
        # Reload requires only the two trusted handoff files, not the original CSV.
        self.path.unlink()
        (self.bundle/"report.json").unlink()
        (self.bundle/"split.npz").unlink()
        result=subprocess.run([sys.executable,"-m","agentic_automl","predict-text","--bundle",str(self.bundle),
                               "--csv",str(new),"--trust-local-model"],capture_output=True,text=True,check=True)
        self.assertEqual(json.loads(result.stdout)["predictions"],["yes","no"])

    def test_drift_count_and_output_refused_before_fit(self):
        self.prepare()
        with patch("agentic_automl.text_run._recipes",side_effect=AssertionError("fit called")):
            for count in (True,7,18):
                with self.assertRaisesRegex(ValueError,"training texts"):
                    run_text(self.path,self.draft,self.bundle,count)
            doc=json.loads(self.draft.read_text())
            doc["retained_records"]+=1
            self.draft.write_text(json.dumps(doc))
            with self.assertRaisesRegex(ValueError,"choices or partition"):
                run_text(self.path,self.draft,self.bundle,8)
            self.prepare()
            self.path.write_bytes(self.path.read_bytes()+b"new,yes,prep\n")
            with self.assertRaisesRegex(ValueError,"changed"):
                run_text(self.path,self.draft,self.bundle,8)
        self.assertFalse(self.bundle.exists())

    def test_empty_vocabulary_no_silent_fallback(self):
        # Unique single-codepoint emoji: no word tokens or three-character grams.
        rows=[(chr(0x1F600+i),y,s) for i,(_,y,s) in enumerate(self.rows)]
        self.prepare(rows)
        with self.assertRaisesRegex(ValueError,"none of the text recipes"):
            run_text(self.path,self.draft,self.bundle,8)
        self.assertFalse(self.bundle.exists())

    def test_skipped_word_recipe_character_recipe_learns(self):
        # Punctuation only; three-character grams are available.
        rows=[(("!!!!" if y=="yes" else "????")+chr(0x1F600+i),y,s)
              for i,(_,y,s) in enumerate(self.rows)]
        self.prepare(rows)
        r=run_text(self.path,self.draft,self.bundle,8)
        self.assertEqual(r["selected_recipe"],"character_logistic")
        self.assertEqual([x["state"] for x in r["validation"]],["skipped","fitted","skipped"])

    def test_tamper_and_invalid_input_fail_before_deserialization(self):
        self.prepare()
        run_text(self.path,self.draft,self.bundle,8)
        new=self.root/"new.csv"
        new.write_text("text\n\n")
        with patch("joblib.load",side_effect=AssertionError("loaded")):
            with self.assertRaises(ValueError):
                predict_text(self.bundle,new)
            new.write_text("text\njoy\n")
            mf=self.bundle/"text-manifest.json"
            m=json.loads(mf.read_text())
            m["dependencies"]["sklearn"]="invalid"
            mf.write_text(json.dumps(m))
            with self.assertRaisesRegex(ValueError,"versions differ"):
                predict_text(self.bundle,new)
            model=self.bundle/"text-model.joblib"
            model.write_bytes(model.read_bytes()+b"x")
            with self.assertRaisesRegex(ValueError,"fingerprint"):
                predict_text(self.bundle,new)

    def test_verbatim_case_and_normalized_policy(self):
        # Distinct case matters for these invented text inputs.
        for _,model in _recipes(17):
            vector=model.steps[0][1]
            self.assertFalse(vector.lowercase)
            self.assertIsNone(vector.strip_accents)
        from agentic_automl.text_run import _prediction_inputs
        p=self.root/"new.csv"
        p.write_text('text\n"  ＡＢＣ EÉ  "\n',encoding="utf-8")
        self.assertEqual(_prediction_inputs(p,{"text_column":"text","text_policy":"verbatim"}),["  ＡＢＣ EÉ  "])
        self.assertEqual(_prediction_inputs(p,{"text_column":"text","text_policy":"normalized"}),["abc eé"])

    def _fresh_csv(self, rows):
        p=self.root/"fresh.csv"
        with p.open("w",newline="",encoding="utf-8") as f:
            csv.writer(f).writerows([("text","label"),*rows])
        return p

    def test_frozen_new_review_counts_and_no_file_changes(self):
        from agentic_automl.text_run import check_text_model
        self.prepare()
        run_text(self.path,self.draft,self.bundle,8)
        p=self._fresh_csv([("joy alpha","yes"),("joy beta","yes"),
                           ("gloom gamma","no"),("gloom delta","no"),
                           ("joy epsilon","no")])
        before={x.name:x.read_bytes() for x in self.bundle.iterdir()}
        # No fit or import of model recipes when rescoring.
        with patch("agentic_automl.text_run._recipes",side_effect=AssertionError("fitting")):
            report=check_text_model(self.bundle,self.path,p)
        self.assertEqual(report["review"]["records"],5)
        self.assertEqual(report["review"]["correct"],4)
        self.assertAlmostEqual(report["review"]["balanced_accuracy"],(2/3+1)/2)
        self.assertEqual(report["constant_answer_reference_review"]["balanced_accuracy"],.5)
        self.assertNotIn("joy alpha",json.dumps(report))
        self.assertEqual(before,{x.name:x.read_bytes() for x in self.bundle.iterdir()})

    def test_review_refuses_old_unused_and_normalized_repeats_before_deserialization(self):
        from agentic_automl.text_run import check_text_model
        self.prepare(policy="verbatim")
        run_text(self.path,self.draft,self.bundle,8)
        import numpy as np
        split=np.load(self.bundle/"split.npz",allow_pickle=False)
        unused=next(i for i in split["training_pool"] if i not in split["acquired"])
        old,label,_=self.rows[unused]
        base=[("joy alpha","yes"),("joy beta","yes"),("gloom gamma","no"),("gloom delta","no")]
        with patch("joblib.load",side_effect=AssertionError("loaded")):
            for bad,reason in [
                (base+[(old.upper(),label)],"match normalized text"),
                (base+[("ＪＯＹ   ALPHA","yes")],"repeated normalized text"),
                (base+[("unfamiliar","maybe")],"unfamiliar categories"),
                (base+[("blank answer","")],"blank"),
                (base[:3],"at least two"),
            ]:
                with self.assertRaisesRegex(ValueError,reason):
                    check_text_model(self.bundle,self.path,self._fresh_csv(bad))
            p=self._fresh_csv(base)
            self.path.write_bytes(self.path.read_bytes()+b"changed,yes,prep\n")
            with self.assertRaisesRegex(ValueError,"fingerprint"):
                check_text_model(self.bundle,self.path,p)

    def test_older_bundle_still_predicts_but_refuses_new_review(self):
        from agentic_automl.text_run import check_text_model
        self.prepare()
        run_text(self.path,self.draft,self.bundle,8)
        m=self.bundle/"text-manifest.json"
        data=json.loads(m.read_text())
        del data["review_origin"]
        m.write_text(json.dumps(data))
        p=self._fresh_csv([("joy alpha","yes"),("joy beta","yes"),
                           ("gloom gamma","no"),("gloom delta","no")])
        with patch("joblib.load",side_effect=AssertionError("loaded")):
            with self.assertRaisesRegex(ValueError,"older bundles"):
                check_text_model(self.bundle,self.path,p)
        self.assertEqual(predict_text(self.bundle,p)["predictions"],["yes","yes","no","no"])
