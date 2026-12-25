import csv
import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from agentic_automl.desk_prepare import prepare_desk_public_data
from agentic_automl.desk_source import save_desk_source
from agentic_automl.idea_revision import record_revision
from agentic_automl.intent import draft_intent
from agentic_automl.public_data import SOURCES,RAISIN_FEATURES
from agentic_automl.public_trial import DERIVED_PINS,check_public_bundle
from agentic_automl.source_review import prepare_reviewed_public_data


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def idea(goal="Classify measured raisin shapes",pause=False):
    return json.dumps(draft_intent(goal,"category","table",pause=pause)).encode()


class DeskPrepareTest(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name)
        self.path=self.root/"desk.db"
        self.out=self.root/"bundle"
        self.rev=record_revision(self.path,idea(),create=True,save_draft=True)["revision"]
        content=io.StringIO(newline="")
        w=csv.writer(content,lineterminator="\n")
        w.writerow([*RAISIN_FEATURES,"Class"])
        for i in range(80):
            w.writerow([i+j for j in range(7)]+["Kecimen" if i%2 else "Besni"])
        self.raw=content.getvalue().encode()
        self.src=self.root/"source.csv"
        self.src.write_bytes(self.raw)
        registry=patch.dict(SOURCES,{"raisin":dict(SOURCES["raisin"],rows=80,
                                      bytes=len(self.raw),source_sha256=sha(self.raw))})
        pins=patch.dict(DERIVED_PINS,{("raisin","Class"):sha(self.raw)})
        registry.start();pins.start()
        self.addCleanup(registry.stop);self.addCleanup(pins.stop)
        self.card=self.save()

    def save(self,token=None,**kw):
        return save_desk_source(self.path,expected_revision=self.rev,
                 expected_source_revision=token,source="raisin",target="Class",**kw)["current_source"]

    def ready(self):
        self.card=self.save(self.card["source_revision"],inputs="yes",answer="yes",evaluation="yes")
        return self.card["source_revision"]

    def run_prepare(self,token,**kw):
        args=dict(confirmed_revision=self.rev,confirmed_source_revision=token)
        args.update(kw)
        return prepare_desk_public_data(self.path,self.out,**args)

    def test_refuses_unknown_declined_and_old_before_any_transfer(self):
        def never(*args):
            self.fail("download not authorized")
        with self.assertRaisesRegex(ValueError,"unresolved or does not match"):
            self.run_prepare(self.card["source_revision"],allow_public_data=True,download=never)
        old=self.card["source_revision"]
        self.card=self.save(old,inputs="yes",answer="no")
        with self.assertRaisesRegex(ValueError,"source review changed"):
            self.run_prepare(old,allow_public_data=True,download=never)
        with self.assertRaisesRegex(ValueError,"unresolved or does not match"):
            self.run_prepare(self.card["source_revision"],allow_public_data=True,download=never)
        self.assertFalse(self.out.exists())

    def test_ready_local_bundle_exact_same_as_existing_path(self):
        token=self.ready()
        before=self.path.read_bytes()
        r=self.run_prepare(token,source_file=self.src)
        self.assertEqual(r["csv_sha256"],sha(self.raw))
        self.assertFalse(r["training_permission"])
        self.assertEqual(r["desk_source_revision"],token)
        check=check_public_bundle(self.out)
        self.assertEqual(check["source_review_sha256"],self.card["review_sha256"])
        self.assertEqual(check["reviewed_goal_sha256"],sha(b"Classify measured raisin shapes"))
        separate=self.root/"direct"
        prepare_reviewed_public_data(self.out/"source-review.json",separate,
                confirmed_review_sha256=self.card["review_sha256"],source_file=self.src)
        for name in ("data.csv","source-manifest.json","source-review.json"):
            self.assertEqual((self.out/name).read_bytes(),(separate/name).read_bytes())
        self.assertEqual(before,self.path.read_bytes())
        with self.assertRaisesRegex(ValueError,"output directory already exists"):
            self.run_prepare(token,source_file=self.src)

    def test_source_changes_during_download_no_output(self):
        token=self.ready()
        def change(*args):
            self.save(token,evaluation="no")
            return self.raw
        with self.assertRaisesRegex(ValueError,"source review changed"):
            self.run_prepare(token,allow_public_data=True,download=change)
        self.assertFalse(self.out.exists())
        self.assertFalse(any(p.name.startswith(".automl-") for p in self.root.iterdir()))

    def test_idea_changes_during_download_no_output(self):
        token=self.ready()
        def change(*args):
            record_revision(self.path,idea(pause=True),save_draft=True,expected_revision=self.rev)
            return self.raw
        with self.assertRaisesRegex(ValueError,"idea changed"):
            self.run_prepare(token,allow_public_data=True,download=change)
        self.assertFalse(self.out.exists())

    def test_reverting_source_answers_does_not_reactivate_old_token(self):
        token=self.ready()
        def change(*args):
            other=self.save(token,evaluation="no")
            reverted=self.save(other["source_revision"],evaluation="yes")
            self.assertEqual(reverted["review_sha256"],self.card["review_sha256"])
            return self.raw
        with self.assertRaisesRegex(ValueError,"source review changed"):
            self.run_prepare(token,allow_public_data=True,download=change)
        self.assertFalse(self.out.exists())

    def test_fixed_download_and_no_local_path_conflict(self):
        token=self.ready()
        calls=[]
        def transfer(url,size):
            calls.append((url,size))
            return self.raw
        r=self.run_prepare(token,allow_public_data=True,download=transfer)
        self.assertEqual(calls,[(SOURCES["raisin"]["url"],len(self.raw))])
        self.assertEqual(r["acquisition"],"public_download")
        self.assertFalse(r["training_started"])
        self.assertEqual(check_public_bundle(self.out)["csv_sha256"],sha(self.raw))

    def test_invalid_source_file_and_bad_access_leave_desk_unchanged(self):
        token=self.ready()
        before=self.path.read_bytes()
        self.src.write_bytes(self.raw+b"x")
        with self.assertRaises(ValueError):
            self.run_prepare(token,source_file=self.src)
        with self.assertRaisesRegex(ValueError,"choose either"):
            self.run_prepare(token,source_file=self.src,allow_public_data=True)
        self.assertFalse(self.out.exists())
        self.assertEqual(before,self.path.read_bytes())
