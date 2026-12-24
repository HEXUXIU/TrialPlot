import unittest
from collections import Counter
from contextlib import redirect_stderr
import io
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from modal_intent_encoding import (
    LABELS,DESCRIPTIONS,CONDITIONS,SEMANTIC_GRAMMAR,PRIOR_SHA,
    prompt_for,semantic_decode,run,CASES,MODEL,CLI,ARCHIVE,MENU,BRIEFS,GRAMMAR
)


class EncodingProbeTest(unittest.TestCase):
    def test_order_and_encoding_only_change_route_interface(self):
        brief="invented goal"
        self.assertEqual(prompt_for(brief,"letters",False),
                         BRIEFS["scaffold"]+"\n"+MENU+"\nReturn exactly one letter.\nUser: "+brief)
        for encoding in ("letters","names"):
            labels=LABELS if encoding=="names" else {k:k for k in LABELS}
            a=prompt_for(brief,encoding,False).split("\n")[1]
            b=prompt_for(brief,encoding,True).split("\n")[1]
            options=[f"{labels[k]}={DESCRIPTIONS[k]}" for k in LABELS]
            self.assertEqual(a.removesuffix(".").split("; "),options)
            self.assertEqual(b.removesuffix(".").split("; "),list(reversed(options)))
        for key,name in LABELS.items():self.assertEqual(semantic_decode(name),key)
        self.assertIsNone(semantic_decode("image_classification please"))

    def test_frozen_prior_and_three_new_conditions(self):
        from modal_intent_encoding import sha
        prior=Path(__file__).with_name("modal-intent-ab-results.json")
        self.assertEqual(sha(prior),PRIOR_SHA)
        a=SimpleNamespace(cli=Path("cli"),model=Path("model"),archive=Path("archive"),prior=prior)
        seen=[]
        def fake(cli,model,cwd,prompt,*,decode,grammar,system):
            self.assertIn(grammar,(GRAMMAR,SEMANTIC_GRAMMAR))
            first=prompt.split("\n")[1].split("=",1)[0]
            seen.append((first,grammar))
            choice=decode("clarify_goal" if grammar==SEMANTIC_GRAMMAR else "Q")
            return {"choice":choice,"status":"valid","prompt_tokens":1,"eval_runs":1}
        with patch("modal_intent_encoding.sha",side_effect=lambda p:{"cli":CLI,"model":MODEL,"archive":ARCHIVE,prior.name:PRIOR_SHA}[p.name]), \
                patch("modal_intent_encoding.invoke",side_effect=fake),redirect_stderr(io.StringIO()):
            result=run(a)
        self.assertEqual(len(seen),75)
        self.assertEqual(Counter(x[0] for x in seen),{"X":25,"table_classification":25,"unsupported_goal":25})
        self.assertEqual(set(result["conditions"]),set(CONDITIONS))
        self.assertEqual(result["prior_letters_forward"]["totals"]["correct"],3)
        self.assertTrue(all(r["totals"]["correct"]==5 for r in result["conditions"].values()))
