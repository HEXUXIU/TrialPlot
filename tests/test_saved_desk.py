import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

from agentic_automl.idea_revision import open_desk,record_revision
from agentic_automl.intent import draft_intent
from agentic_automl.handoff import MAX_INTENT_BYTES


def raw(goal="我想比较哪些纸片适合染色。",pause=False,answer="category"):
    return json.dumps(draft_intent(goal,answer,"table",language="zh",pause=pause),
                      ensure_ascii=False).encode()


class SavedDeskTest(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.dir=Path(self.temp.name)
        self.path=self.dir/"desk.db"
        self.original=raw()
        self.first=self.save(self.original,create=True)["revision"]
        self.calls=[]

    def save(self,value,**kw):
        return record_revision(self.path,value,save_draft=True,**kw)

    def check(self,workflow,language):
        self.calls.append(workflow)
        return dict(workflow=workflow,state="workflow_checks_passed",training_started=False,
                    next_read_only_check="check-csv",next_step="核对数据")

    def reopen(self,token=None,checker=None):
        return open_desk(self.path,token,language="zh",environment=checker or self.check)

    def test_resume_without_original_file_or_permission(self):
        if os.name=="posix":
            self.assertEqual(self.path.stat().st_mode & 0o077,0)
        result=self.reopen()
        self.assertEqual(result["idea"]["goal"],json.loads(self.original)["goal"])
        self.assertEqual(result["state"],"idea_review_needed")
        self.assertFalse(result["training_started"])
        self.assertFalse(result["training_permission"])
        self.assertFalse(result["environment_checked"])
        self.assertEqual(self.calls,[])
        result=self.reopen(self.first)
        self.assertEqual(result["state"],"sample_review_needed")
        self.assertEqual(self.calls,["table-classification"])
        self.assertFalse(result["training_permission"])

    def test_pause_return_and_expired_confirmation(self):
        paused=self.save(raw(pause=True),expected_revision=self.first)["revision"]
        self.assertEqual(self.reopen()["state"],"paused")
        resumed=self.save(self.original,expected_revision=paused)["revision"]
        self.assertNotEqual(resumed,self.first)
        self.assertEqual(self.reopen()["state"],"idea_review_needed")
        stale=self.reopen(self.first)
        self.assertEqual(stale["state"],"idea_changed")
        self.assertIsNone(stale["idea"])
        self.assertIsNone(stale["route"])
        self.assertEqual(self.calls,[])

    def test_concurrent_diagnostic_hides_superseded_idea(self):
        def change(workflow,language):
            report=self.check(workflow,language)
            self.save(raw("new idea"),expected_revision=self.first)
            return report
        result=self.reopen(self.first,change)
        self.assertEqual(result["state"],"idea_changed")
        self.assertTrue(result["environment_checked"])
        self.assertIsNone(result["idea"])
        self.assertIsNone(result["next_read_only_check"])
        self.assertEqual(self.reopen()["idea"]["goal"],"new idea")

    def test_concurrent_writers_preserve_one_complete_draft(self):
        barrier=Barrier(2)
        def update(goal):
            barrier.wait(timeout=5)
            try:
                return self.save(raw(goal),expected_revision=self.first)
            except ValueError as exc:
                self.assertIn("idea changed",str(exc))
                return None
        with ThreadPoolExecutor(max_workers=2) as pool:
            futures=[pool.submit(update,g) for g in ("one","two")]
            results=[f.result(timeout=10) for f in futures]
        self.assertEqual(sum(r is not None for r in results),1)
        winner=next(g for g,r in zip(("one","two"),results) if r)
        self.assertEqual(self.reopen()["idea"]["goal"],winner)

    def test_corrupt_draft_fails_closed_and_no_auto_repair(self):
        for content in (raw("tampered"),b"",b"x"*(MAX_INTENT_BYTES+1)):
            with sqlite3.connect(self.path) as db:
                db.execute("UPDATE trialplot_desk_v1 SET draft=?",(content,))
            before=self.path.read_bytes()
            with self.assertRaises(ValueError):
                self.reopen(self.first)
            with self.assertRaises(ValueError):
                self.save(self.original,expected_revision=self.first)
            self.assertEqual(self.path.read_bytes(),before)
        self.assertEqual(self.calls,[])

    def test_existing_fingerprint_only_state_not_converted_or_overwritten(self):
        other=self.dir/"pointer.db"
        first=record_revision(other,self.original,create=True)["revision"]
        before=other.read_bytes()
        with self.assertRaisesRegex(ValueError,"fingerprint-only"):
            open_desk(other)
        with self.assertRaisesRegex(ValueError,"matching"):
            record_revision(other,self.original,save_draft=True,expected_revision=first)
        with self.assertRaisesRegex(ValueError,"matching"):
            record_revision(self.path,self.original,expected_revision=self.first)
        self.assertEqual(other.read_bytes(),before)
        self.assertNotIn(self.original,other.read_bytes())
        self.assertEqual(self.reopen()["revision"],self.first)

    def test_cli_installed_style_reopen_disconnected(self):
        p=self.dir/"idea.json"
        db=self.dir/"new.db"
        p.write_bytes(self.original)
        source=Path(__file__).resolve().parents[1]
        code="""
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
        def run(*args):
            return subprocess.run([sys.executable,"-B","-c",code,*args,"--state-file",str(db)],
                                  env=dict(os.environ,PYTHONPATH=str(source)),cwd=self.dir,
                                  capture_output=True,text=True,timeout=10)
        saved=run("save-desk","--intent-draft",str(p),"--create")
        self.assertEqual(saved.returncode,0,saved.stderr)
        p.unlink()
        result=run("open-desk","--language","zh")
        self.assertEqual(result.returncode,0,result.stderr)
        self.assertEqual(json.loads(result.stdout)["idea"]["goal"],json.loads(self.original)["goal"])
        self.assertFalse(json.loads(result.stdout)["training_permission"])
