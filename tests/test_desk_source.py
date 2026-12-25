import json
from pathlib import Path
import sqlite3
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

from agentic_automl.desk_source import save_desk_source
from agentic_automl.idea_revision import open_desk,record_revision
from agentic_automl.intent import draft_intent


def raw(goal="Predict simulated building heating loads.",pause=False):
    return json.dumps(draft_intent(goal,"number","table",numeric_answers="recorded",
                                   pause=pause)).encode()


class DeskSourceTest(unittest.TestCase):
    def setUp(self):
        self.t=tempfile.TemporaryDirectory()
        self.addCleanup(self.t.cleanup)
        self.path=Path(self.t.name)/"desk.sqlite"
        self.idea=record_revision(self.path,raw(),create=True,save_draft=True)["revision"]

    def save(self,token=None,**kw):
        args=dict(expected_revision=self.idea,expected_source_revision=token,
                  source="building-energy",target="heating_load")
        args.update(kw)
        return save_desk_source(self.path,**args)["current_source"]

    def open(self):
        return open_desk(self.path)

    def test_one_question_at_a_time_and_original_goal(self):
        self.assertIsNone(self.open()["current_source"])
        a=self.save()
        self.assertEqual(a["review"]["question"]["field"],"inputs")
        b=self.save(a["source_revision"],inputs="yes")
        self.assertEqual(b["review"]["question"]["field"],"answer")
        c=self.save(b["source_revision"],answer="yes")
        self.assertEqual(c["review"]["question"]["field"],"evaluation")
        d=self.save(c["source_revision"],evaluation="yes")
        self.assertEqual(d["review"]["state"],"source_review_ready")
        self.assertEqual(d["review"]["goal"],self.open()["idea"]["goal"])
        self.assertFalse(d["review"]["training_permission"])
        self.assertFalse(d["review"]["downloaded"])
        self.assertEqual(self.open()["current_source"],d)
        self.assertEqual(self.save(d["source_revision"]),d)

    def test_source_change_resets_answers_and_token(self):
        a=self.save(inputs="yes",answer="yes",evaluation="yes")
        b=self.save(a["source_revision"],target="cooling_load")
        self.assertEqual(b["review"]["choices"],dict.fromkeys(("inputs","answer","evaluation"),"unknown"))
        c=self.save(b["source_revision"],target="heating_load",inputs="yes",answer="yes",evaluation="yes")
        self.assertNotEqual(c["source_revision"],a["source_revision"])
        self.assertEqual(c["review_sha256"],a["review_sha256"])
        with self.assertRaisesRegex(ValueError,"source review changed"):
            self.save(a["source_revision"])

    def test_decline_remains_declined_not_training(self):
        a=self.save(inputs="yes",answer="no")
        self.assertEqual(a["review"]["state"],"source_does_not_match")
        self.assertEqual(self.open()["current_source"],a)
        self.assertFalse(self.open()["training_permission"])
        self.assertEqual(self.open()["idea"]["goal"],a["review"]["goal"])

    def test_idea_change_deactivates_old_source_and_pause(self):
        a=self.save(inputs="yes",answer="yes",evaluation="yes")
        paused=record_revision(self.path,raw(pause=True),save_draft=True,expected_revision=self.idea)["revision"]
        o=self.open()
        self.assertIsNone(o["current_source"])
        self.assertTrue(o["earlier_source_inactive"])
        self.assertEqual(o["state"],"paused")
        with self.assertRaisesRegex(ValueError,"idea changed"):
            self.save(a["source_revision"])
        with self.assertRaisesRegex(ValueError,"source does not match"):
            self.save(expected_revision=paused)
        self.idea=record_revision(self.path,raw(),save_draft=True,expected_revision=paused)["revision"]
        self.assertIsNone(self.open()["current_source"])
        b=self.save()
        self.assertNotEqual(b["source_revision"],a["source_revision"])
        self.assertFalse(self.open()["earlier_source_inactive"])

    def test_incompatible_kind_rejected(self):
        with self.assertRaisesRegex(ValueError,"source does not match"):
            self.save(source="raisin",target="Class")
        self.assertIsNone(self.open()["current_source"])

    def test_concurrent_source_updates_one_winner(self):
        a=self.save()
        barrier=Barrier(2)
        def update(v):
            barrier.wait(timeout=3)
            try:
                return self.save(a["source_revision"],inputs=v)
            except ValueError as exc:
                self.assertIn("source review changed",str(exc))
                return None
        with ThreadPoolExecutor(max_workers=2) as ex:
            f=[ex.submit(update,v) for v in ("yes","no")]
            r=[p.result(timeout=10) for p in f]
        self.assertEqual(sum(x is not None for x in r),1)
        self.assertEqual(self.open()["current_source"],next(x for x in r if x is not None))

    def test_corrupt_active_discussion_not_silently_replaced(self):
        a=self.save()
        with sqlite3.connect(self.path) as db:
            db.execute("UPDATE trialplot_desk_source_v1 SET draft=?",(b"{}",))
        b=self.path.read_bytes()
        with self.assertRaisesRegex(ValueError,"fingerprint"):
            self.open()
        with self.assertRaisesRegex(ValueError,"fingerprint"):
            self.save(a["source_revision"])
        self.assertEqual(self.path.read_bytes(),b)

    def test_changed_source_during_environment_check_reflected(self):
        a=self.save()
        def check(workflow,language):
            self.save(a["source_revision"],inputs="yes")
            return dict(workflow=workflow,state="workflow_checks_passed",
                        training_started=False,next_read_only_check="check-numeric-target",next_step="inspect")
        o=open_desk(self.path,self.idea,environment=check)
        self.assertEqual(o["current_source"]["review"]["question"]["field"],"answer")
        self.assertFalse(o["training_permission"])
