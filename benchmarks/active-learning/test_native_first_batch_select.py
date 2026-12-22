import json
from pathlib import Path
import unittest

from native_first_batch_select import choose


class SelectionTest(unittest.TestCase):
    def test_tie_leaves_the_first_arm_in_place(self):
        self.assertEqual(choose([.7, .7, .7]), 0)
        self.assertEqual(choose([.6, .8, .8]), 1)

    def test_saved_choices_match_only_choice_data_and_disclose_union_cost(self):
        ledger = json.loads(Path(__file__).with_name("native-first-batch-select.json").read_text())
        for family in ledger["datasets"].values():
            for _, b, coverage, val, picks, review, union, control in family["records"]:
                self.assertEqual(picks, [choose(coverage), choose(val)])
                self.assertTrue(all(0 <= x <= 1 for x in [*review, control]))
                self.assertLessEqual(b, union)
                self.assertLessEqual(union, min(3 * b, family["training_pool"]))
