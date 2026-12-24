from collections import Counter
from contextlib import redirect_stderr
import io
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from modal_intent_ab import CASES,GRAMMAR,decode,score,totals,run


class ModalIntentTest(unittest.TestCase):
    def test_gold_balance_and_strict_decoding(self):
        self.assertEqual(Counter(c[2] for c in CASES),dict(A=3,B=3,C=3,D=3,E=3,Q=5,X=5))
        self.assertEqual(len({c[0] for c in CASES}),25)
        self.assertEqual(decode("E"),"E")
        for x in ("A B","E.","", "q", "Z"):
            self.assertIsNone(decode(x))
        self.assertEqual(totals([c[2] for c in CASES])["correct"],25)
        self.assertEqual(totals(["Q"]*25)["unnecessary_question"],20)

    def test_refusal_and_wrong_route_separate(self):
        self.assertEqual(score("A","Q")["wrong_direct_route"],1)
        self.assertEqual(score("A","Q")["ambiguity_not_asked"],1)
        self.assertEqual(score("Q","X")["unsupported_goal_missed"],1)
        self.assertEqual(score(None,"A")["invalid"],1)
        self.assertEqual(score("X","A")["wrong_direct_route"],0)

    def test_only_brief_and_same_menu_sent_no_gold_or_results(self):
        seen=[]
        def fake(cli,model,cwd,prompt,*,decode,grammar,system):
            self.assertEqual(grammar,GRAMMAR)
            self.assertNotIn("gold",prompt)
            matches=[c for c in CASES if prompt.endswith(c[1])]
            self.assertEqual(len(matches),1)
            seen.append(matches[0][0])
            return {"status":"valid","choice":"Q","prompt_tokens":1,"eval_runs":1}
        a=SimpleNamespace(cli=Path("cli"),archive=Path("archive"),model=Path("model"))
        from modal_intent_ab import CLI,ARCHIVE,MODEL
        with patch("modal_intent_ab.sha",side_effect=lambda p:{"cli":CLI,"archive":ARCHIVE,"model":MODEL}[p.name]), \
                patch("modal_intent_ab.invoke",side_effect=fake),redirect_stderr(io.StringIO()):
            result=run(a)
        self.assertEqual(len(seen),100)
        self.assertEqual(Counter(seen),{c[0]:4 for c in CASES})
        self.assertTrue(result["replay"]["bare"]["status_and_choice_match"])
        self.assertEqual(result["primary"]["scaffold"]["totals"]["correct"],5)
