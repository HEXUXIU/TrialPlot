import unittest

from dialogue_change_binary import OPTIONS, prompt, score
from dialogue_revision_ab import CASES


class DialogueChangeTest(unittest.TestCase):
    def test_reused_cases_and_order(self):
        for i, (_, earlier, latest, _) in enumerate(CASES):
            text = prompt(earlier, latest, i)
            self.assertIn(" | ".join(OPTIONS if i%2==0 else OPTIONS[::-1]),text)
            self.assertTrue(text.endswith("Earlier user: "+earlier+"\nFinal user: "+latest))
        self.assertEqual(sum(gold=="revise" for _,_,_,gold in CASES),6)

    def test_invalid_is_not_a_success(self):
        self.assertEqual(score("changed","revise")["tp"],1)
        for gold in ("pause","agree","clarify"):
            self.assertEqual(score("changed",gold)["fp"],1)
            self.assertEqual(score("unchanged",gold)["tn"],1)
            self.assertEqual(score(None,gold),dict(tp=0,fn=0,tn=0,fp=0,invalid=1))
        self.assertEqual(score("unchanged","revise")["fn"],1)
        self.assertEqual(score(None,"revise")["fn"],1)
