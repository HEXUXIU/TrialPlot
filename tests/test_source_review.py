import csv
import hashlib
import io
import itertools
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from agentic_automl.public_data import SOURCES,RAISIN_FEATURES
from agentic_automl.public_trial import DERIVED_PINS,check_public_bundle,draft_public_trial,run_public_trial
from agentic_automl.source_review import draft_source_review,verified_source_review,prepare_reviewed_public_data,CHECKS,CHOICES


def sha(b):
    return hashlib.sha256(b).hexdigest()


def raw(d):
    return json.dumps(d,ensure_ascii=False).encode()


class SourceReviewTest(unittest.TestCase):
    def test_all_decision_combinations_one_question_or_preserve(self):
        idea="我想估算真实建筑电费。"
        for choices in itertools.product(CHOICES,repeat=3):
            decisions=dict(zip(CHECKS,choices))
            d=draft_source_review(idea,"building-energy","heating_load",**decisions,language="zh")
            self.assertEqual(d["goal"],idea)
            self.assertEqual(d["goal_sha256"],sha(idea.encode()))
            self.assertFalse(d["downloaded"] or d["training_permission"] or d["training_started"])
            if "no" in choices:
                self.assertEqual(d["state"],"source_does_not_match")
                self.assertIsNone(d["question"])
            elif "unknown" in choices:
                self.assertEqual(d["state"],"source_discussion_open")
                self.assertEqual(d["question"]["field"],CHECKS[choices.index("unknown")])
            else:
                self.assertEqual(d["state"],"source_review_ready")
                self.assertIsNone(d["question"])
            self.assertEqual(verified_source_review(raw(d)),d)

    def test_wrong_or_unresolved_refuses_before_preparing(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);path=root/"review.json";out=root/"out"
            for choices in (dict(inputs="yes",answer="no",evaluation="no"),dict(inputs="yes")):
                b=raw(draft_source_review("Actual bills","building-energy","heating_load",**choices))
                path.write_bytes(b)
                with patch("agentic_automl.public_data.prepare_public_data",side_effect=AssertionError("prepare")):
                    with self.assertRaisesRegex(ValueError,"unresolved or does not match"):
                        prepare_reviewed_public_data(path,out,confirmed_review_sha256=sha(b),allow_public_data=True)
                self.assertFalse(out.exists())

    def test_stale_or_altered_draft_cannot_prepare(self):
        d=draft_source_review("shape measurements","raisin","Class",
                              inputs="yes",answer="yes",evaluation="yes")
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);f=root/"review";out=root/"out"
            b=raw(d);f.write_bytes(b)
            with patch("agentic_automl.public_data.prepare_public_data",side_effect=AssertionError("prepare")):
                with self.assertRaisesRegex(ValueError,"current review"):
                    prepare_reviewed_public_data(f,out,confirmed_review_sha256="0"*64,allow_public_data=True)
                for edit in (dict(training_permission=True),dict(goal="different"),dict(choices={"inputs":"yes","answer":"yes","evaluation":"no"}),
                             dict(source_candidate={**d["source_candidate"],"url":"https://example.invalid"})):
                    bad=raw({**d,**edit});f.write_bytes(bad)
                    with self.assertRaises(ValueError):
                        prepare_reviewed_public_data(f,out,confirmed_review_sha256=sha(bad),allow_public_data=True)
                repeated=b.replace(b'"language": "en"',b'"language": "en", "language": "en"')
                self.assertNotEqual(b,repeated)
                f.write_bytes(repeated)
                with self.assertRaisesRegex(ValueError,"repeats a field"):
                    prepare_reviewed_public_data(f,out,confirmed_review_sha256=sha(repeated),allow_public_data=True)
                self.assertFalse(out.exists())

    def test_bundle_binds_review_and_original_goal(self):
        fixture=io.StringIO(newline="")
        w=csv.writer(fixture,lineterminator="\n")
        w.writerow([*RAISIN_FEATURES,"Class"])
        for i in range(80):
            w.writerow([i+k for k in range(7)]+["Kecimen" if i%2 else "Besni"])
        table=fixture.getvalue().encode()
        spec=dict(SOURCES["raisin"],rows=80,bytes=len(table),source_sha256=sha(table))
        with patch.dict(SOURCES,{"raisin":spec}),patch.dict(DERIVED_PINS,{("raisin","Class"):sha(table)}),tempfile.TemporaryDirectory() as temp:
            p=Path(temp);src=p/"source.csv";src.write_bytes(table)
            f=p/"review.json";bundle=p/"data";out=p/"model"
            goal="Classify measured shapes"
            b=raw(draft_source_review(goal,"raisin","Class",inputs="yes",answer="yes",evaluation="yes"))
            f.write_bytes(b)
            result=prepare_reviewed_public_data(f,bundle,confirmed_review_sha256=sha(b),source_file=src)
            self.assertEqual(result["source_review_sha256"],sha(b))
            self.assertEqual((bundle/"source-review.json").read_bytes(),b)
            check=check_public_bundle(bundle)
            self.assertEqual(check["reviewed_goal_sha256"],sha(goal.encode()))
            self.assertFalse(check["training_started"])
            with self.assertRaisesRegex(ValueError,"research idea differs"):
                draft_public_trial(bundle,"Use raw photos",20,out)
            draft=draft_public_trial(bundle,goal,20,out)
            trial=p/"trial.json";r=raw(draft);trial.write_bytes(r)
            # Source-review tampering or a missing file blocks later replay.
            source_review=bundle/"source-review.json"
            source_review.write_bytes(b+b"\n")
            with patch("agentic_automl.core.run",side_effect=AssertionError("fit")):
                with self.assertRaisesRegex(ValueError,"fingerprint differs"):
                    run_public_trial(bundle,trial,confirmed_draft_sha256=sha(r))
                source_review.unlink()
                with self.assertRaises(ValueError):
                    check_public_bundle(bundle)
            self.assertFalse(out.exists())
