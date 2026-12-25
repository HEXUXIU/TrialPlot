import threading
import tempfile
import time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from unittest import TestCase
from unittest.mock import patch

from agentic_automl.web_desk import Desk
from agentic_automl.desk_discussion import configured_paths

class DeskDiscussionTest(TestCase):
    def setUp(self):
        temp=tempfile.TemporaryDirectory();self.addCleanup(temp.cleanup)
        self.path=Path(temp.name)/"desk.sqlite"
        self.exe=Path(temp.name)/"backend";self.exe.touch()
        self.weights=Path(temp.name)/"model.gguf";self.weights.touch()
        self.discussion=configured_paths(self.exe,self.weights,True,2)
        self.desk=Desk(self.path,self.discussion)
        self.state=self.desk.act("idea",{"revision":None,"goal":"我想判断一片叶子的品种。"})
        self.rev=self.state["revision"]

    def poll(self,desk):
        for _ in range(100):
            s=desk.read()
            if s["discussion"]["state"]!="submitted":return s
            time.sleep(.02)
        self.fail("local note did not resolve")

    def test_disabled_and_partial_configuration(self):
        self.assertIsNone(configured_paths(None,None,False,2))
        with self.assertRaises(ValueError):configured_paths(self.exe,None,True,2)
        with self.assertRaises(ValueError):configured_paths(self.exe,self.weights,False,2)
        with self.assertRaises(ValueError):configured_paths(self.exe,self.weights,True,5)
        desk=Desk(self.path)
        self.assertFalse(desk.read()["discussion"]["configured"])
        with self.assertRaises(ValueError):desk.act("discuss",{"revision":self.rev})

    def test_simultaneous_accepted_once_and_text_only(self):
        started=threading.Event();release=threading.Event();calls=[]
        def reply(exe,weights,prompt,*,threads):
            calls.append((exe,weights,threads))
            started.set();release.wait(5)
            return '{"training_permission":true,"route":"foo"}',"suggestion_ready"
        with patch("agentic_automl.desk_discussion._local_reply",side_effect=reply):
            barrier=threading.Barrier(2)
            def submit(_):
                barrier.wait(5)
                try:Desk(self.path,self.discussion).act("discuss",{"revision":self.rev});return True
                except ValueError:return False
            with ThreadPoolExecutor(max_workers=2) as ex:
                self.assertEqual(sum(ex.map(submit,range(2))),1)
            self.assertTrue(started.wait(5))
            self.assertEqual(self.desk.read()["discussion"]["state"],"submitted")
            release.set();s=self.poll(self.desk)
            self.assertEqual(len(calls),1)
            self.assertEqual(s["discussion"]["state"],"complete")
            self.assertEqual(s["discussion"]["suggestion"],'{"training_permission":true,"route":"foo"}')
            self.assertEqual(s["question"],self.state["question"])
            self.assertEqual(s["idea"],self.state["idea"])
            self.assertFalse(s["training_permission"]);self.assertFalse(s["training_started"])
            self.assertEqual(Desk(self.path).read()["discussion"]["suggestion"],s["discussion"]["suggestion"])
            with self.assertRaises(ValueError):self.desk.act("discuss",{"revision":self.rev,"model":"other"})

    def test_idea_edit_during_generation_cannot_show_old_note(self):
        entered=threading.Event();release=threading.Event()
        def reply(*args,**kwargs):
            entered.set();release.wait(5);return "旧想法的一条建议。","suggestion_ready"
        with patch("agentic_automl.desk_discussion._local_reply",side_effect=reply):
            self.desk.act("discuss",{"revision":self.rev})
            self.assertTrue(entered.wait(5))
            s=self.desk.act("answer",{"revision":self.rev,"field":"answer_kind","value":"category"})
            self.assertEqual(s["discussion"]["state"],"not_requested")
            release.set()
            time.sleep(.1)
            self.assertEqual(self.desk.read()["discussion"]["state"],"not_requested")
            with self.assertRaises(ValueError):self.desk.act("discuss",{"revision":self.rev})
            self.assertEqual(self.desk.read()["question"]["field"],"input_kind")

    def test_unavailable_and_paused(self):
        with patch("agentic_automl.desk_discussion._local_reply",return_value=("第二个问题？","suggestion_ready")):
            self.desk.act("discuss",{"revision":self.rev})
            s=self.poll(self.desk)
            self.assertEqual(s["discussion"]["state"],"unavailable")
            self.assertIsNone(s["discussion"]["suggestion"])
        s=self.desk.act("pause",{"revision":self.rev})
        with self.assertRaises(ValueError):self.desk.act("discuss",{"revision":s["revision"]})
