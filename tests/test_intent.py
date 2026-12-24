import hashlib
import itertools
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from agentic_automl.intent import (
    draft_intent,ANSWER_KINDS,INPUT_KINDS,HORIZONS,PAST,ROUTES,
)


class IntentTest(unittest.TestCase):
    def test_goal_is_preserved_without_keyword_guess(self):
        idea="不能裁剪，想看图片，不是生成。\nActually no table."
        report=draft_intent(idea,language="zh")
        self.assertEqual(report["goal"],idea)
        self.assertEqual(report["goal_sha256"],hashlib.sha256(idea.encode()).hexdigest())
        self.assertEqual(report["state"],"needs_clarification")
        self.assertEqual(report["question"]["field"],"answer_kind")
        self.assertIsNone(report["route"])
        self.assertTrue(report["owner_review_required"])

    def test_one_missing_question_then_proposed_route(self):
        goal="Next observation after recorded history"
        a=draft_intent(goal,"forecast")
        b=draft_intent(goal,"forecast","time-series")
        c=draft_intent(goal,"forecast","time-series","next")
        d=draft_intent(goal,"forecast","time-series","next","available")
        self.assertEqual([r["question"]["field"] for r in (a,b,c)],
                         ["input_kind","forecast_horizon","past_observations"])
        self.assertEqual((d["state"],d["route"],d["next_read_only_check"]),
                         ("route_proposed","one-step-forecast","check-forecast-data"))
        self.assertTrue(all(not r["training_started"] and r["owner_review_required"] for r in (a,b,c,d)))
        self.assertTrue(all(r["goal"]==goal for r in (a,b,c,d)))

    def test_explicit_pause_keeps_idea_without_repeat_question(self):
        r=draft_intent("Let me think",answer_kind="category",language="zh",pause=True)
        self.assertEqual(r["state"],"intent_paused")
        self.assertIsNone(r["question"])
        self.assertIsNone(r["route"])
        self.assertEqual(r["proposed"]["answer_kind"],"category")
        self.assertFalse(r["training_started"])
        r=draft_intent("Let me think",answer_kind="category",language="zh")
        self.assertEqual(r["question"]["field"],"input_kind")

    def test_all_nonforecast_pairs_never_guess_task(self):
        for a,b in itertools.product(ANSWER_KINDS,INPUT_KINDS):
            if a=="forecast":continue
            r=draft_intent("Original intent",a,b)
            self.assertFalse(r["training_started"])
            self.assertTrue(r["owner_review_required"])
            if (a,b)==("category","audio"):
                self.assertEqual(r["question"]["field"],"audio_scope")
                self.assertIsNone(r["route"])
            elif (a,b)==("number","table"):
                self.assertEqual(r["question"]["field"],"numeric_answers")
                self.assertIsNone(r["route"])
            elif (a,b) in ROUTES:
                self.assertEqual((r["route"],r["next_read_only_check"]),ROUTES[a,b])
                self.assertEqual(r["state"],"route_proposed")
            else:
                self.assertIsNone(r["route"])
                self.assertIsNone(r["next_read_only_check"])
                self.assertIn(r["state"],("needs_clarification","research_only"))

    def test_forecast_gate_never_replaces_longer_horizon(self):
        for horizon,past in itertools.product(HORIZONS,PAST):
            r=draft_intent("My prediction idea","forecast","time-series",horizon,past)
            self.assertEqual(r["route"] is not None,(horizon,past)==("next","available"))
            if horizon=="multiple":
                self.assertEqual(r["reason_code"],"longer_horizon")
            elif horizon=="next" and past=="unavailable":
                self.assertEqual(r["reason_code"],"past_unavailable")
            self.assertFalse(r["training_started"])

    def test_unsupported_or_corrected_answer_not_rerouted(self):
        examples=[("other","image"),("other","audio"),("number","image"),("category","time-series")]
        for answer,source in examples:
            r=draft_intent("Keep exploring",answer,source)
            self.assertEqual(r["state"],"research_only")
            self.assertIsNone(r["route"])
        with self.assertRaisesRegex(ValueError,"forecast details"):
            draft_intent("Changed idea","category","image","next","available")
        with self.assertRaisesRegex(ValueError,"explicit"):
            draft_intent("Changed idea","generation","text")

    def test_audio_scope_explicit_and_pause(self):
        goal="想从录音研究声音，不知道哪种答案"
        r=draft_intent(goal,"category","audio",language="zh")
        self.assertEqual(r["state"],"needs_clarification")
        self.assertEqual(r["question"]["field"],"audio_scope")
        a=draft_intent(goal,"category","audio",language="zh",audio_scope="whole-clip-category")
        self.assertEqual((a["route"],a["next_read_only_check"]),("audio-classification","check-audio-data"))
        self.assertIn("不",a["scope_note"])
        self.assertTrue(a["owner_review_required"])
        self.assertFalse(a["training_started"])
        x=draft_intent(goal,"category","audio",audio_scope="other")
        self.assertEqual(x["state"],"research_only")
        self.assertIsNone(x["route"])
        p=draft_intent(goal,"category","audio",audio_scope="whole-clip-category",pause=True)
        self.assertEqual(p["state"],"intent_paused")
        self.assertIsNone(p["route"])
        self.assertIsNone(p["question"])
        for result in (r,a,x,p):
            self.assertEqual(result["goal"],goal)
        with self.assertRaisesRegex(ValueError,"recording scope"):
            draft_intent(goal,"category","image",audio_scope="whole-clip-category")

    def test_numeric_availability_preserves_goal_and_distinguishes_no_answers(self):
        goal="估计纸样晾干时间"
        expected={"recorded":("numeric-prediction","check-numeric-target"),
                  "blank":("numeric-measurements","plan-numeric-measurements"),
                  "planned":("numeric-measurement-resume","check-numeric-measurement-answers"),
                  "supplement":("numeric-supplement","plan-numeric-supplement"),
                  "supplement-planned":("numeric-supplement-resume","check-numeric-supplement-answers")}
        for mode,pair in expected.items():
            r=draft_intent(goal,"number","table",language="zh",numeric_answers=mode)
            self.assertEqual((r["route"],r["next_read_only_check"]),pair)
            self.assertEqual(r["goal"],goal)
            self.assertEqual(r["proposed"]["numeric_answers"],mode)
            self.assertFalse(r["training_started"])
            self.assertTrue(r["owner_review_required"])
            p=draft_intent(goal,"number","table",pause=True,numeric_answers=mode)
            self.assertEqual(p["state"],"intent_paused")
            self.assertIsNone(p["route"])
            self.assertIsNone(p["question"])
        r=draft_intent(goal,"number","table",numeric_answers="mixed")
        self.assertEqual(r["reason_code"],"mixed_numeric_answers_need_review")
        self.assertIsNone(r["route"])
        with self.assertRaisesRegex(ValueError,"numerical answer availability"):
            draft_intent(goal,"category","table",numeric_answers="blank")

    def test_local_cli_does_not_load_ml_or_open_user_files(self):
        program="""
import sys
class BlockML:
    def find_spec(self,name,*args):
        if name.split('.')[0] in {'numpy','scipy','sklearn','joblib','PIL','torch','pandas'}:
            raise AssertionError('ML imported: '+name)
sys.meta_path.insert(0,BlockML())
def audit(event,args):
    if event.startswith('socket.'): raise AssertionError(event)
sys.addaudithook(audit)
from agentic_automl.__main__ import main
main()
"""
        checkout=str(Path(__file__).resolve().parents[1])
        import os
        with tempfile.TemporaryDirectory() as td:
            before=list(Path(td).iterdir())
            p=subprocess.run([sys.executable,"-c",program,"draft-intent","--goal","My photo idea",
                              "--answer-kind","category","--input-kind","image","--language","zh"],
                             cwd=td,env=dict(os.environ,PYTHONPATH=checkout),capture_output=True,text=True,check=True)
            r=json.loads(p.stdout)
            self.assertEqual(r["route"],"image-classification")
            self.assertFalse(r["training_started"])
            self.assertEqual(list(Path(td).iterdir()),before)
