import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from agentic_automl.audio_trial import prepare_audio_trial, checked_audio_draft


class AudioTrialTest(unittest.TestCase):
    def setUp(self):
        # Abstract recording metadata only; no synthetic or real audio.
        self.rows=[(str(i),str(i),d,s,str(i)) for i,(d,s,k) in enumerate(
            (d,s,k) for d in ("a","b") for s in ("fit-a","fit-b","v","r") for k in range(12))]
        self.audit={"state":"audio_data_checked_not_started","status":"checked","blank_answers":0,
                    "audio_column":"file","target_column":"answer","source_column":"source",
                    "validation_source":"v","review_source":"r","csv_sha256":"original"}
        self.mock=patch("agentic_automl.audio_trial.prepare_audio_audit",return_value=(self.audit,self.rows))
        self.reader=self.mock.start()
        self.addCleanup(self.mock.stop)
        self.opts=dict(fit_per_category=8,validation_per_category=3,fit_balance="category-and-source",
                       recipe_menu="compare",seed=42)

    def prepare(self,**kwargs):
        return prepare_audio_trial(None,None,self.audit,**(self.opts|kwargs))

    def test_nested_balanced_and_stable_partitions(self):
        draft,rows,parts=self.prepare()
        larger,_,q=self.prepare(fit_per_category=16,recipe_menu="compact")
        self.assertTrue(set(parts["fit"])<set(q["fit"]))
        self.assertEqual(parts["validation"],q["validation"])
        self.assertEqual(parts["review"],q["review"])
        self.assertEqual(draft["partitions"]["fit"]["records_per_source_sorted"],[8,8])
        self.assertEqual(draft["partitions"]["validation"]["records"],6)
        self.assertEqual(draft["partitions"]["review"]["records"],24)
        self.assertEqual(draft["proposed_candidate_fits"],6)
        self.assertEqual(larger["proposed_candidate_fits"],2)
        self.assertFalse(draft["training_started"])
        self.assertTrue(draft["owner_confirmation_required"])
        for a,b in (("fit","validation"),("validation","review"),("fit","review")):
            self.assertFalse(set(parts[a])&set(parts[b]))
            self.assertFalse({rows[i][3] for i in parts[a]}&{rows[i][3] for i in parts[b]})
        self.assertEqual(draft,self.prepare()[0])
        self.assertNotIn("fit-a",json.dumps(draft))
        self.assertNotIn('"a"',json.dumps(draft))

    def test_malformed_budget_or_menu_rejected(self):
        for kw in ({"fit_per_category":True},{"fit_per_category":7},
                   {"fit_per_category":9},{"fit_per_category":26},
                   {"validation_per_category":13},{"seed":-1},
                   {"recipe_menu":[]},{"fit_balance":"automatic"}):
            with self.subTest(kw=kw),self.assertRaises(ValueError):
                self.prepare(**kw)

    def test_exact_audit_replay_and_draft_tamper_rejected(self):
        draft,_,_=self.prepare()
        self.reader.return_value=(self.audit|{"csv_sha256":"changed"},self.rows)
        with self.assertRaisesRegex(ValueError,"changed"):
            self.prepare()
        self.reader.return_value=(self.audit,self.rows)
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/"draft.json"
            p.write_text(json.dumps(draft))
            self.assertEqual(checked_audio_draft(None,None,p)[0],draft)
            draft["partition_sha256"]="tampered"
            p.write_text(json.dumps(draft))
            with self.assertRaisesRegex(ValueError,"changed"):
                checked_audio_draft(None,None,p)

    def test_requires_resolved_conflicts_known_answers_and_three_sources(self):
        for changes,reason in (({"status":"needs_review"},"resolve"),
                               ({"blank_answers":1},"blank"),
                               ({"review_source":None},"separate")):
            self.audit.update(changes)
            with self.assertRaisesRegex(ValueError,reason):
                self.prepare()
            self.audit.update(status="checked",blank_answers=0,review_source="r")

    def test_category_only_is_explicit_not_fallback(self):
        # Remove one category from one fitting source, retain elsewhere.
        self.rows[:]=[r for r in self.rows if (r[2],r[3])!=("a","fit-a")]
        with self.assertRaisesRegex(ValueError,"scope"):
            self.prepare()
        draft,_,_=self.prepare(fit_balance="category")
        self.assertEqual(draft["partitions"]["fit"]["records"],16)
