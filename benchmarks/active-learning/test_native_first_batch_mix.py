import json
from pathlib import Path
import unittest

from native_first_batch_mix import mix


class MixTest(unittest.TestCase):
    def test_duplicates_are_not_charged_and_every_budget_is_a_prefix(self):
        orders = ([0, 1, 2, 3, 4, 5], [0, 3, 2, 1, 4], [0, 4, 1, 5])
        expected = [0, 3, 4, 1, 2, 5]
        for budget in range(7):
            self.assertEqual(mix(orders, budget).tolist(), expected[:budget])
        with self.assertRaisesRegex(ValueError, "distinct"):
            mix(orders, 7)

    def test_uniform_arm_replays_existing_scores_at_same_budget(self):
        directory = Path(__file__).parent
        current = json.loads((directory / "native-first-batch-mix.json").read_text())
        control = json.loads((directory / "native-first-batch-fit.json").read_text())
        for name, rows in current["results"].items():
            self.assertEqual(len(rows), 96)
            self.assertEqual([row[:3] for row in rows],
                             [row[:3] for row in control["results"][name]])
            for _, b, _, _, overlap in rows:
                self.assertGreaterEqual(overlap, 1)
                self.assertLessEqual(overlap, b)
