from contextlib import redirect_stderr
from collections import Counter
import io
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from current_contract_probe import (CASES, MENU, case_sha, label, score, prompt, run,
                                    SYSTEM, GRAMMAR, PREFIX, CLI, ARCHIVE, MODEL4)


class CurrentContractProbeTest(unittest.TestCase):
    def test_frozen_contrasts_cover_every_current_step(self):
        self.assertEqual(case_sha(),"881e9b5a8f002aece0d698c36c24c13c44220eadf01a4b6e36c993593c8048f0")
        labels=[label(b,d) for _,b,d in CASES]
        self.assertEqual(set(labels),set(MENU))
        self.assertEqual(Counter(labels)["explore"],6)
        for i in range(0,len(labels),2):
            self.assertNotEqual(labels[i],labels[i+1])
        self.assertEqual(score("image_category","explore")["unsupported_overwritten"],1)
        self.assertEqual(score("ask_answer","table_category")["unnecessary_question"],1)
        self.assertEqual(score("numeric_recorded","ask_numeric")["missing_question"],1)
        self.assertEqual(score("explore","audio_category")["supported_deferred"],1)

    def test_matched_prompts_only_explicit_idea_and_menu(self):
        args=SimpleNamespace(cli=Path("cli"),archive=Path("archive"),model=Path("model"))
        pins={"cli":CLI,"archive":ARCHIVE,"model":MODEL4}
        calls=[]
        def fake(cli,model,cwd,content,*,system,grammar,decode,assistant_prefix):
            self.assertEqual(system,SYSTEM)
            self.assertEqual(grammar,GRAMMAR)
            self.assertEqual(assistant_prefix,PREFIX)
            calls.append(content)
            return {"choice":decode("explore"),"status":"valid","prompt_tokens":1,"eval_runs":1}
        with patch("current_contract_probe.sha",side_effect=lambda p:pins[p.name]),patch(
                "current_contract_probe.invoke",side_effect=fake),redirect_stderr(io.StringIO()):
            r=run(args)
        expected=[]
        for i,(_,brief,_) in enumerate(CASES):
            order=("bare","preserve") if i%2==0 else ("preserve","bare")
            expected.extend(prompt(brief,arm,i) for arm in order)
        self.assertEqual(calls,expected)
        self.assertEqual(r["calls"],44)
        self.assertEqual(r["summary"]["bare"]["correct"],6)
        self.assertEqual(r["summary"]["preserve"]["correct"],6)
        self.assertFalse(r["training_started"])
        self.assertFalse(r["user_confirmation_simulated"])
        self.assertTrue(all(row["owner_review_required"] and not row["training_started"] for row in r["records"]))
        self.assertEqual([row["goal"] for row in r["records"]],[c[1] for c in CASES])
        pins["model"]="wrong"
        with patch("current_contract_probe.sha",side_effect=lambda p:pins[p.name]),patch(
                "current_contract_probe.invoke",side_effect=AssertionError("must not invoke")):
            with self.assertRaisesRegex(ValueError,"fingerprint"):
                run(args)
