import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from agentic_automl.handoff import prepare_handoff
from agentic_automl.intent import draft_intent


def raw(draft):
    return json.dumps(draft,ensure_ascii=False).encode()


def digest(data):
    return hashlib.sha256(data).hexdigest()


class HandoffTest(unittest.TestCase):
    def setUp(self):
        self.idea=raw(draft_intent("private idea", "category","image",language="zh"))
        self.calls=[]

    def checker(self, workflow, language):
        self.calls.append((workflow,language))
        return dict(workflow=workflow,state="workflow_checks_passed",
                    training_started=False,next_read_only_check="check-image-data",next_step="review photos")

    def test_confirmed_exact_snapshot_only(self):
        a=prepare_handoff(self.idea,environment=self.checker)
        self.assertEqual(a["state"],"idea_review_needed")
        self.assertEqual(self.calls,[])
        self.assertNotIn("private idea",repr(a))
        self.assertIsNone(a["next_read_only_check"])
        new=self.idea+b"\n"
        b=prepare_handoff(new,digest(self.idea),environment=self.checker)
        self.assertEqual(b["state"],"idea_changed")
        self.assertEqual(self.calls,[])
        c=prepare_handoff(new,digest(new),language="zh",environment=self.checker)
        self.assertEqual(self.calls,[("image-classification","zh")])
        self.assertEqual(c["state"],"sample_review_needed")
        self.assertFalse(c["training_permission"])
        self.assertFalse(c["training_started"])
        self.assertTrue(c["sample_review_required"])
        self.assertEqual(c["next_read_only_check"],"check-image-data")

    def test_pause_research_and_open_question_never_diagnose(self):
        for idea,state in ((draft_intent("later","category","image",pause=True),"paused"),
                           (draft_intent("locate lesions","other","image"),"research_open"),
                           (draft_intent("my recording","category","audio"),"discussion_open")):
            data=raw(idea)
            report=prepare_handoff(data,digest(data),environment=self.checker)
            self.assertEqual(report["state"],state)
            self.assertIsNone(report["next_read_only_check"])
            self.assertEqual(report["question"] is not None,state=="discussion_open")
        self.assertEqual(self.calls,[])

    def test_forged_draft_refused_before_environment(self):
        for field,value in (("route","table-classification"),("training_started",True),
                            ("owner_review_required",False),("next_read_only_check","run-image"),
                            ("goal","different"),("question",{},)):
            draft=json.loads(self.idea)
            draft[field]=value
            data=raw(draft)
            with self.assertRaises(ValueError):
                prepare_handoff(data,digest(data),environment=self.checker)
        duplicate=self.idea[:-1]+b',"route":"image-classification"}'
        with self.assertRaises(ValueError):
            prepare_handoff(duplicate,environment=self.checker)
        self.assertEqual(self.calls,[])

    def test_blocked_environment_preserved_and_wrong_route_rejected(self):
        def blocked(workflow,language):
            return dict(workflow=workflow,state="setup_needed",training_started=False,
                        next_step="missing image reader",next_read_only_check=None)
        r=prepare_handoff(self.idea,digest(self.idea),environment=blocked)
        self.assertEqual(r["state"],"environment_needs_attention")
        self.assertEqual(r["route"],"image-classification")
        self.assertIsNone(r["next_read_only_check"])
        for wrong in ("run-image","check-csv"):
            def wrong_check(workflow,language):
                env=self.checker(workflow,language)
                env["next_read_only_check"]=wrong
                return env
            with self.assertRaises(ValueError):
                prepare_handoff(self.idea,digest(self.idea),environment=wrong_check)

    def test_numeric_idea_needs_explicit_answer_availability_and_new_confirmation(self):
        from agentic_automl.doctor import diagnose_workflow
        calls=[]
        def env(workflow,language):
            calls.append(workflow)
            return diagnose_workflow((3,12,0),lambda n:None,workflow,language=language)
        unknown=raw(draft_intent("paper","number","table"))
        self.assertEqual(prepare_handoff(unknown,digest(unknown),environment=env)["state"],"discussion_open")
        self.assertEqual(calls,[])
        blank=raw(draft_intent("paper","number","table",numeric_answers="blank"))
        self.assertEqual(prepare_handoff(blank,digest(unknown),environment=env)["state"],"idea_changed")
        self.assertEqual(calls,[])
        self.assertEqual(prepare_handoff(blank,digest(blank),environment=env)["next_read_only_check"],"plan-numeric-measurements")
        planned=raw(draft_intent("paper","number","table",numeric_answers="planned"))
        self.assertEqual(prepare_handoff(planned,digest(planned),environment=env)["next_read_only_check"],"check-numeric-measurement-answers")
        mixed=raw(draft_intent("paper","number","table",numeric_answers="mixed"))
        self.assertEqual(prepare_handoff(mixed,digest(mixed),environment=env)["state"],"research_open")
        self.assertEqual(calls,["numeric-measurements","numeric-measurement-resume"])
        legacy=json.loads(blank)
        del legacy["proposed"]["numeric_answers"]
        del legacy["scope_note"]
        legacy["route"]="numeric-prediction";legacy["next_read_only_check"]="check-numeric-target"
        b=raw(legacy)
        with self.assertRaisesRegex(ValueError,"older numerical idea"):
            prepare_handoff(b,digest(b),environment=env)
        self.assertEqual(len(calls),2)

    def test_unconfirmed_cli_without_ml_or_sockets(self):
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
        checkout=str(Path(__file__).resolve().parents[1])
        with tempfile.TemporaryDirectory() as td:
            path=Path(td)/"idea.json"
            path.write_bytes(self.idea)
            for flags,code in (([],0),(["--confirmed-intent-sha256","wrong"],2)):
                p=subprocess.run([sys.executable,"-B","-c",program,"prepare-handoff","--intent-draft",str(path),*flags],
                                 cwd=td,env=dict(os.environ,PYTHONPATH=checkout),
                                 capture_output=True,text=True,timeout=30)
                self.assertEqual(p.returncode,code,p.stderr)
                report=json.loads(p.stdout)
                self.assertFalse(report["environment_checked"])
                self.assertEqual(path.read_bytes(),self.idea)
                self.assertEqual(list(Path(td).iterdir()),[path])

    @unittest.skipUnless(hasattr(os,"mkfifo") and hasattr(os,"O_NONBLOCK"),"requires FIFO support")
    def test_fifo_draft_fails_without_waiting(self):
        root=Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as td:
            path=Path(td)/"fifo"
            os.mkfifo(path)
            result=subprocess.run([sys.executable,"-m","agentic_automl","prepare-handoff","--intent-draft",str(path)],
                                  cwd=root,capture_output=True,text=True,timeout=5)
            self.assertEqual(result.returncode,2)
            self.assertIn("regular",result.stderr)

    def test_supplement_requires_explicit_choice_and_new_confirmation(self):
        from agentic_automl.doctor import diagnose_workflow
        calls=[]
        def env(workflow,language):
            calls.append(workflow)
            return diagnose_workflow((3,12,0),lambda n:None,workflow,language=language)
        mixed=raw(draft_intent("my paper idea","number","table",numeric_answers="mixed"))
        self.assertEqual(prepare_handoff(mixed,digest(mixed),environment=env)["state"],"research_open")
        proposal=raw(draft_intent("my paper idea","number","table",numeric_answers="supplement"))
        resume=raw(draft_intent("my paper idea","number","table",numeric_answers="supplement-planned"))
        pause=raw(draft_intent("my paper idea","number","table",numeric_answers="supplement",pause=True))
        for snapshot,confirmed,state in ((proposal,None,"idea_review_needed"),
                                         (proposal,digest(mixed),"idea_changed"),
                                         (resume,digest(proposal),"idea_changed"),
                                         (pause,digest(pause),"paused")):
            r=prepare_handoff(snapshot,confirmed,environment=env)
            self.assertEqual(r["state"],state)
            self.assertIsNone(r["next_read_only_check"])
            self.assertFalse(r["training_permission"])
        self.assertEqual(calls,[])
        for snapshot,expected in ((proposal,"plan-numeric-supplement"),(resume,"check-numeric-supplement-answers")):
            result=prepare_handoff(snapshot,digest(snapshot),environment=env)
            self.assertEqual(result["next_read_only_check"],expected)
            self.assertTrue(result["sample_review_required"])
            self.assertFalse(result["training_permission"])
        forged=json.loads(proposal);forged["next_read_only_check"]="run-numeric-supplement"
        with self.assertRaises(ValueError):
            prepare_handoff(raw(forged),environment=env)
        self.assertEqual(calls,["numeric-supplement","numeric-supplement-resume"])
