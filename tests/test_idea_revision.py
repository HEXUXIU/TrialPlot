import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
import unittest

from agentic_automl.idea_revision import record_revision, current_handoff
from agentic_automl.intent import draft_intent


def draft(answer="category", input_kind="image", **kw):
    return json.dumps(draft_intent("private original goal",answer,input_kind,**kw),
                      ensure_ascii=False).encode()


class IdeaRevisionTest(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path=Path(self.temp.name)/"idea.sqlite"
        self.original=draft()
        self.initial=record_revision(self.path,self.original,create=True)
        self.calls=[]

    def check(self,workflow,language):
        self.calls.append(workflow)
        return dict(workflow=workflow,state="workflow_checks_passed",training_started=False,
                    next_read_only_check="check-image-data",next_step="review samples")

    def handoff(self,raw,token=None,checker=None):
        return current_handoff(self.path,raw,token,environment=checker or self.check)

    def test_revert_does_not_reactivate_confirmation(self):
        first=self.initial["revision"]
        self.assertEqual(self.handoff(self.original)["state"],"idea_review_needed")
        self.assertEqual(self.handoff(self.original,first)["state"],"sample_review_needed")
        no_change=record_revision(self.path,self.original,expected_revision=first)
        self.assertEqual(no_change["revision"],first)
        self.assertFalse(no_change["changed"])
        other=draft("other")
        second=record_revision(self.path,other,expected_revision=first)["revision"]
        self.assertEqual(self.handoff(other,second)["state"],"research_open")
        self.assertEqual(self.handoff(self.original,first)["state"],"idea_changed")
        third=record_revision(self.path,self.original,expected_revision=second)["revision"]
        self.assertNotIn(third,(first,second))
        stale=self.handoff(self.original,first)
        self.assertEqual(stale["state"],"idea_changed")
        self.assertIsNone(stale["route"])
        self.assertEqual(self.calls,["image-classification"])
        self.assertEqual(self.handoff(self.original)["state"],"idea_review_needed")
        self.assertEqual(self.handoff(self.original,third)["state"],"sample_review_needed")
        self.assertEqual(self.calls,["image-classification"]*2)
        self.assertNotIn(b"private original goal",self.path.read_bytes())

    def test_pause_and_resume_require_fresh_review(self):
        first=self.initial["revision"]
        paused=draft(pause=True)
        pause_token=record_revision(self.path,paused,expected_revision=first)["revision"]
        self.assertEqual(self.handoff(paused,pause_token)["state"],"paused")
        self.assertEqual(self.handoff(self.original,first)["state"],"idea_changed")
        resumed=record_revision(self.path,self.original,expected_revision=pause_token)["revision"]
        self.assertEqual(self.handoff(self.original,first)["state"],"idea_changed")
        self.assertEqual(self.handoff(self.original)["state"],"idea_review_needed")
        self.assertNotEqual(resumed,first)
        self.assertEqual(self.calls,[])

    def test_numeric_answer_status_revision_invalidates_old_approval(self):
        from agentic_automl.doctor import diagnose_workflow
        first=self.initial["revision"]
        blank=draft("number","table",numeric_answers="blank")
        b=record_revision(self.path,blank,expected_revision=first)["revision"]
        planned=draft("number","table",numeric_answers="planned")
        p=record_revision(self.path,planned,expected_revision=b)["revision"]
        self.assertNotEqual(b,p)
        self.assertEqual(self.handoff(blank,b)["state"],"idea_changed")
        self.assertEqual(self.handoff(planned,b)["state"],"idea_changed")
        self.assertEqual(self.calls,[])
        def check(workflow,language):
            self.calls.append(workflow)
            return diagnose_workflow((3,12,0),lambda name:None,workflow,language=language)
        r=self.handoff(planned,p,checker=check)
        self.assertEqual(r["next_read_only_check"],"check-numeric-measurement-answers")
        self.assertEqual(self.calls,["numeric-measurement-resume"])
        self.assertFalse(r["training_permission"])

    def test_concurrent_replacement_exactly_one_winner(self):
        for index in range(30):
            value=self.original+b"\n"*index
            if index==0:
                first=self.initial["revision"]
            else:
                first=record_revision(self.path,value,expected_revision=first)["revision"]
            barrier=Barrier(2)
            def update(raw):
                barrier.wait(timeout=5)
                try:
                    return record_revision(self.path,raw,expected_revision=first)
                except ValueError as exc:
                    self.assertIn("idea changed",str(exc))
                    return None
            with ThreadPoolExecutor(max_workers=2) as ex:
                a=ex.submit(update,draft("other")); b=ex.submit(update,draft("number","table"))
                out=[v for v in (a.result(timeout=10),b.result(timeout=10)) if v]
            self.assertEqual(len(out),1)
            first=out[0]["revision"]
            self.assertEqual(self.handoff(self.original,self.initial["revision"])["state"],"idea_changed")
        self.assertEqual(self.calls,[])

    def test_revision_during_read_only_diagnostic_suppresses_old_route(self):
        first=self.initial["revision"]
        def concurrent(workflow,language):
            result=self.check(workflow,language)
            record_revision(self.path,draft("other"),expected_revision=first)
            return result
        report=self.handoff(self.original,first,checker=concurrent)
        self.assertEqual(report["state"],"idea_changed")
        self.assertTrue(report["environment_checked"])
        self.assertIsNone(report["next_read_only_check"])
        self.assertFalse(report["training_permission"])
        self.assertNotEqual(report["revision"],first)

    def test_refusals_leave_existing_state_and_dont_create_on_bad_draft(self):
        before=self.path.read_bytes()
        with self.assertRaises(FileExistsError):
            record_revision(self.path,self.original,create=True)
        self.assertEqual(self.path.read_bytes(),before)
        with self.assertRaises(ValueError):
            record_revision(self.path,draft("other"),expected_revision="0"*64)
        self.assertEqual(self.path.read_bytes(),before)
        missing=Path(self.temp.name)/"absent.sqlite"
        with self.assertRaises(ValueError):
            record_revision(missing,b"not JSON",create=True)
        self.assertFalse(missing.exists())
        with self.assertRaises(FileNotFoundError):
            current_handoff(missing,self.original)
        self.assertFalse(missing.exists())
        if os.name=="posix":
            self.assertEqual(self.path.stat().st_mode & 0o077,0)

    def test_cli_pending_does_not_import_ml_or_open_sockets(self):
        source=Path(__file__).resolve().parents[1]
        raw=Path(self.temp.name)/"draft.json"
        raw.write_bytes(self.original)
        program="""
import sys
class BlockML:
    def find_spec(self,name,*a):
        if name.split('.')[0] in {'numpy','scipy','sklearn','joblib','PIL','torch','pandas'}:
            raise AssertionError(name)
sys.meta_path.insert(0,BlockML())
sys.addaudithook(lambda event,args: (_ for _ in ()).throw(AssertionError(event)) if event.startswith('socket.') else None)
from agentic_automl.__main__ import main
main()
"""
        def run(command,*flags):
            return subprocess.run([sys.executable,"-B","-c",program,command,
                                   "--state-file",str(self.path),"--intent-draft",str(raw),*flags],
                                  cwd=self.temp.name,env=dict(os.environ,PYTHONPATH=str(source)),
                                  capture_output=True,text=True,timeout=10)
        p=run("prepare-current-handoff")
        self.assertEqual(p.returncode,0,p.stderr)
        self.assertEqual(json.loads(p.stdout)["state"],"idea_review_needed")
        p=run("prepare-current-handoff","--confirmed-revision","old")
        self.assertEqual(p.returncode,2,p.stderr)
        self.assertEqual(json.loads(p.stdout)["state"],"idea_changed")
        raw.write_bytes(draft("other"))
        p=run("record-intent-revision","--expected-revision",self.initial["revision"])
        self.assertEqual(p.returncode,0,p.stderr)
        p=run("prepare-current-handoff","--confirmed-revision",json.loads(p.stdout)["revision"])
        self.assertEqual(p.returncode,0,p.stderr)
        self.assertEqual(json.loads(p.stdout)["state"],"research_open")
