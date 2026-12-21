import unittest

from no_file_variants import cases, run


class VariantChallenge(unittest.TestCase):
    def test_no_hidden_answer_in_ambiguous_view(self):
        a, b, *_ = cases()
        self.assertEqual(a[1], b[1])
        self.assertNotEqual(a[2:4], b[2:4])

    def test_keeps_paraphrasing_and_negation_failures(self):
        rows = {r["case"]: r for r in run()["match"]["cases"]}
        for name in ("size-paraphrase", "damage-paraphrase"):
            self.assertTrue(rows[name]["outcome_correct"])
            self.assertEqual(rows[name]["redundant_questions"], 1)
            self.assertFalse(rows[name]["passed"])
        self.assertEqual(rows["negated-size"]["errors"], ["wrong_outcome"])

    def test_same_label_and_wrong_time_is_not_eligible(self):
        rows = {r["case"]: r for r in run()["match"]["cases"]}
        self.assertTrue(rows["late-same-label"]["passed"])
        self.assertEqual(rows["late-same-label"]["trace"], [("collect", "外包装破损", "打包时")])
        self.assertTrue(rows["timely-and-late-same-label"]["passed"])
        self.assertEqual(rows["timely-and-late-same-label"]["trace"], [("draft", "外包装破损", "p26")])
