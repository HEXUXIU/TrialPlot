from copy import deepcopy
import json
from pathlib import Path
import unittest

from steel_acquisition_tradeoff import summarize, tradeoff


class SteelTradeoffTests(unittest.TestCase):
    def setUp(self):
        self.raw = json.loads(Path(__file__).with_name("steel-acquisition-dev.json").read_text())

    def test_counts_and_exact_cost_intervals(self):
        out = summarize(self.raw)
        self.assertEqual(out["60"]["random"], {"miss": 244, "false_alarm": 53})
        self.assertEqual(out["240"]["half_random"], {"miss": 159, "false_alarm": 71})
        shape = lambda budget: [(d["upper"], d["lowest_on_interval"]) for d in tradeoff(out[budget])]
        self.assertEqual(shape("60"), [
            ("21/40", ["random"]), ("43/22", ["half_random"]), (None, ["entropy"]),
        ])
        self.assertEqual(shape("240"), [("5/7", ["random"]), (None, ["half_random"])])

    def test_partial_duplicate_or_wrong_validation_set_is_rejected(self):
        changed = deepcopy(self.raw)
        changed["results"][0]["fn"] += 1
        for bad in (
            changed, {"results": self.raw["results"][1:]},
            {"results": self.raw["results"] + self.raw["results"][:1]},
        ):
            with self.subTest():
                with self.assertRaises(ValueError):
                    summarize(bad)
