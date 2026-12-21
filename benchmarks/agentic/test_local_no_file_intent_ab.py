import unittest

from local_no_file_intent_ab import decode, evaluate
from no_file_variants import cases


class IntentAB(unittest.TestCase):
    def test_only_one_menu_choice_is_accepted(self):
        for bad in ("", "D S", "Q。", "yes", "D\nS"):
            self.assertIsNone(decode(bad))
        self.assertEqual(decode("D"), "D")

    def test_same_query_can_resolve_to_either_owner_intent(self):
        a, b, *_ = cases()
        for case in (a, b):
            score = evaluate("Q", case)
            self.assertTrue(score["passed"])
            self.assertEqual(score["questions"], 1)
        self.assertNotEqual(evaluate("Q", a)["trace"][-1], evaluate("Q", b)["trace"][-1])

    def test_choice_uses_timing_and_invalid_is_not_repaired(self):
        late = cases()[5]
        self.assertTrue(evaluate("D", late)["passed"])
        self.assertEqual(evaluate("D", late)["trace"], [("collect", "外包装破损", "打包时")])
        self.assertFalse(evaluate(None, late)["passed"])
