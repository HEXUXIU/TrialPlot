"""Exercise caps and the legal transitions without a model download."""
import itertools
import json
import re
import unittest

from local_search_ab_car import RECIPES, action_grammar, decode_action, legal_actions, search


class SequentialSearchTest(unittest.TestCase):
    def test_parser_accepts_only_the_documented_action(self):
        self.assertEqual(decode_action('{"try":"forest"}'), {"try": "forest"})
        self.assertEqual(decode_action('{"finish":"linear"}'), {"finish": "linear"})
        for text in ('{"try":"forest","try":"linear"}', '{"try":"shell"}',
                     '{"try":"forest","extra":1}', '{"try":[]}', 'try linear',
                     '[]', '{"finish":"linear"} extra', '{"finish": NaN}'):
            with self.subTest(text=text):
                self.assertIsNone(decode_action(text))

    def simulate(self, commands):
        prompts, recipes = [], []
        choices = iter(commands)

        def ask(history):
            prompts.append(history)
            op, name = next(choices)
            return {"status": "valid", "choice": {op: name}}

        def fit(recipe):
            recipes.append(recipe)
            return {"balanced_accuracy": 0.3 + 0.1 * len(recipes), "sha256": "private"}

        return search(ask, fit), prompts, recipes

    def test_see_only_prior_validation_scores_and_commit_tested_recipe(self):
        summary, prompts, recipes = self.simulate(
            [("try", "linear"), ("try", "forest"), ("finish", "forest")])
        self.assertEqual(summary["final"], "forest")
        self.assertEqual(recipes, ["linear", "forest"])
        self.assertEqual(prompts, [(), (("linear", 0.4),), (("linear", 0.4), ("forest", 0.5))])

    def test_cannot_retry_or_exceed_fit_cap_or_finish_untested_recipe(self):
        for commands, n in (
            ([("finish", "forest")], 0),
            ([("try", "linear"), ("try", "linear")], 1),
            ([("try", "linear"), ("finish", "forest")], 1),
            ([("try", "linear"), ("try", "tree8"), ("try", "forest")], 2),
        ):
            with self.subTest(commands=commands):
                summary, _, recipes = self.simulate(commands)
                self.assertIsNone(summary["final"])
                self.assertEqual(summary["status"], "invalid_transition")
                self.assertEqual(len(recipes), n)


    def test_menus_match_transition_rules_at_every_reachable_state(self):
        for n in range(3):
            for tried in itertools.permutations(RECIPES, n):
                actions = legal_actions(tried)
                self.assertEqual(actions, legal_actions(reversed(tried)))
                self.assertEqual({a["finish"] for a in actions if "finish" in a}, set(tried))
                self.assertEqual({a["try"] for a in actions if "try" in a},
                                 set(RECIPES) - set(tried) if n < 2 else set())
                self.assertTrue(all(decode_action(json.dumps(a)) == a for a in actions))


    def test_grammar_contains_exactly_the_current_legal_actions(self):
        for n in range(3):
            for tried in itertools.combinations(RECIPES, n):
                grammar = action_grammar(tried)
                prefix = "root ::= "
                self.assertTrue(grammar.startswith(prefix))
                fragments = grammar[len(prefix):].split(" | ")
                self.assertTrue(all(re.fullmatch(r'"(?:[^"\\]|\\.)*"', f) for f in fragments))
                self.assertEqual([json.loads(json.loads(f)) for f in fragments], legal_actions(tried))
