import json
from pathlib import Path
import unittest
from unittest.mock import patch

from sklearn.exceptions import ConvergenceWarning
from pendigits_first_batch_replay import ARMS, BUDGETS, SEEDS, score, summarize


class ReplayTest(unittest.TestCase):
    def test_ledgers_include_every_predeclared_fold_seed_budget_and_arm(self):
        source = Path(__file__).with_name("pendigits-first-batch-replay.json")
        data = json.loads(source.read_text())
        records = data["records"]
        expected = [(f, s, b) for f in range(5) for s in SEEDS for b in BUDGETS]
        self.assertEqual([(r["fold"], r["seed"], r["budget"]) for r in records], expected)
        for r in records:
            for a in ARMS:
                value = r[a]["balanced_accuracy"]
                self.assertTrue(0 <= value <= 1)
                if r[a]["failure"] is not None:
                    self.assertEqual(value, 0)
        self.assertEqual(summarize(records), data["summary"])

    def test_nonconvergence_is_a_retained_zero_not_a_dropped_pair(self):
        with patch("pendigits_first_batch_replay.fit_one", side_effect=ConvergenceWarning("not fitted")):
            self.assertEqual(score(None, None, None, None, None),
                             {"balanced_accuracy": 0, "failure": "ConvergenceWarning"})
