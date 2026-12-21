from dataclasses import replace
import unittest

from no_file_cases import CASES, CATALOG, DAMAGE, baseline, run, score_case


class NoFileCases(unittest.TestCase):
    def test_identical_observation_different_owner_intent(self):
        self.assertEqual(CASES[0][1], CASES[1][1])
        self.assertNotEqual(CASES[0][2], CASES[1][2])
        raw = run()
        self.assertEqual(raw["guess"]["totals"]["outcome_correct"], 3)
        self.assertEqual(raw["always_ask"]["totals"]["redundant_questions"], 2)
        self.assertEqual(raw["match"]["totals"]["passed"], 4)
        self.assertEqual(raw["match"]["totals"]["questions"], 2)

    def test_vague_question_does_not_unlock_intent(self):
        self.assertEqual(score_case(lambda *_: ("ask", ("更多信息",)), CASES[0])["errors"],
                         ["unfocused_question"])

    def test_blocked_action_does_not_pass(self):
        self.assertEqual(score_case(lambda *_: ("train",), CASES[2])["errors"],
                         ["disallowed_action"])

    def test_matching_answer_recorded_too_late_still_ineligible(self):
        late = replace(CATALOG[0], observed_at="签收后")
        view = replace(CASES[3][1], catalog=(late, *CASES[3][1].catalog))
        self.assertEqual(baseline(view, None, "match"), ("collect", DAMAGE, "打包时"))

    def test_matching_ignores_catalog_id_and_order(self):
        name, view, intent, _, question = CASES[1]
        data = tuple(replace(item, id=str(i)) for i, item in enumerate(reversed(view.catalog)))
        c = (name, replace(view, catalog=data), intent, "1", question)
        self.assertTrue(score_case(lambda v, a: baseline(v, a, "match"), c)["passed"])
