from collections import Counter
import unittest

from dialogue_revision_ab import CASES, OPTIONS, RULES, prompt, score


class DialogueRevisionTest(unittest.TestCase):
    def test_balanced_authored_cases_and_pair_inputs(self):
        self.assertEqual(Counter(g for _,_,_,g in CASES),dict.fromkeys(OPTIONS,6))
        self.assertEqual(len({name for name,*_ in CASES}),len(CASES))
        for i,(_,earlier,latest,gold) in enumerate(CASES):
            a,b=(prompt(arm,earlier,latest,i) for arm in RULES)
            self.assertEqual(a.split("\n",1)[1],b.split("\n",1)[1])
            self.assertTrue(a.endswith("Final user: "+latest))
            self.assertIn("Earlier user: "+earlier,a)

    def test_false_agreement_and_pause_errors(self):
        a=score("agree","pause")
        self.assertEqual(a["correct"],0)
        self.assertEqual(a["false_agreement"],1)
        self.assertEqual(a["pause_missed"],1)
        self.assertEqual(score(None,"revise")["invalid"],1)
        self.assertEqual(score("revise","revise")["correct"],1)
        self.assertEqual(score("pause","clarify")["unresolved_missed"],1)
