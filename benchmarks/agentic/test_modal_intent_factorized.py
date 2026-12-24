from collections import Counter
from contextlib import redirect_stderr
import io
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from modal_intent_factorized import (
    candidate,proposed_contract,grammar as option_grammar,ANSWER,INPUT,run,MODEL15,ARCHIVE,CLI,PRIOR_SHA,CASES
)


class FactorizedIntentTest(unittest.TestCase):
    def test_combine_dimensions_and_keep_forecast_readiness(self):
        self.assertEqual(candidate("category","table"),"A")
        self.assertEqual(candidate("number","table"),"B")
        self.assertEqual(candidate("next_reading","series"),"C")
        self.assertEqual(candidate("category","text"),"D")
        self.assertEqual(candidate("category","image"),"E")
        self.assertEqual(candidate("longer_forecast","series"),"X")
        self.assertEqual(candidate("other_answer","unclear_input"),"X")
        self.assertEqual(candidate("category","audio"),"X")
        self.assertEqual(candidate("unclear_answer","text"),"Q")
        self.assertEqual(candidate("category","unclear_input"),"Q")
        self.assertIsNone(candidate(None,"table"))
        r=proposed_contract("Predict temperature","next_reading","series")
        self.assertIsNone(r["route"])
        self.assertEqual(r["question"]["field"],"past_observations")
        self.assertTrue(r["owner_review_required"])
        self.assertFalse(r["training_started"])

    def test_frozen_contract_reproduces_recorded_hypotheses(self):
        record=json.loads(Path(__file__).with_name("modal-intent-factorized-results.json").read_text())
        brief={c[0]:c[1] for c in CASES}
        for r in record["factorized"]["rows"]:
            self.assertEqual(proposed_contract(brief[r["case"]],r["answer_request"]["choice"],
                                               r["input_request"]["choice"],historical=True),r["contract"])

    def test_live_numeric_and_audio_hypotheses_do_not_skip_questions(self):
        for a,b,field in (("number","table","numeric_answers"),("category","audio","audio_scope")):
            live=proposed_contract("Invented goal",a,b)
            self.assertEqual(live["state"],"needs_clarification")
            self.assertEqual(live["question"]["field"],field)
            self.assertIsNone(live["route"])
            self.assertTrue(live["owner_review_required"])
            self.assertFalse(live["training_started"])

    def test_two_independent_prompts_no_gold_or_second_answer(self):
        prior=Path(__file__).with_name("modal-intent-model-size-forward.json")
        a=SimpleNamespace(cli=Path("cli"),model=Path("model"),archive=Path("archive"),prior=prior)
        calls=[]
        def fake(cli,model,cwd,prompt,*,decode,grammar: str,system):
            options=ANSWER if "What kind of answer" in prompt else INPUT
            self.assertEqual(grammar,option_grammar(options))
            match=[c for c in CASES if prompt.endswith(c[1])]
            self.assertEqual(len(match),1)
            calls.append(match[0][0])
            pick="unclear_answer" if options is ANSWER else "unclear_input"
            return {"choice":decode(pick),"status":"valid","prompt_tokens":1,"eval_runs":1}
        with patch("modal_intent_factorized.sha",side_effect=lambda p:{"cli":CLI,"model":MODEL15,"archive":ARCHIVE,prior.name:PRIOR_SHA}[p.name]), \
                patch("modal_intent_factorized.invoke",side_effect=fake),redirect_stderr(io.StringIO()):
            result=run(a)
        self.assertEqual(Counter(calls),{c[0]:2 for c in CASES})
        self.assertEqual(result["calls"],50)
        self.assertEqual(result["factorized"]["totals"]["correct"],5)
        self.assertTrue(all(r["contract"]["owner_review_required"] and not r["contract"]["training_started"]
                            for r in result["factorized"]["rows"]))
