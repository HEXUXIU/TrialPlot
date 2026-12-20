"""Check coverage and matched development-run budgets in the saved evidence."""
import json
from pathlib import Path
import unittest

from fixed_car_pair import FOLDS
from local_search_ab_car import CALL_CAP, FIT_CAP


class CarThreeFoldRecordTest(unittest.TestCase):
    def test_saved_runs_match_fixed_control_folds_and_replay_selections(self):
        root = Path(__file__).parent
        fixed = json.loads((root / "car-fixed-pair.json").read_text())
        self.assertEqual(tuple(row["fold"] for row in fixed["folds"]), FOLDS)
        for f in fixed["folds"]:
            index = f["fold"]
            file = "car-search-constrained.json" if index == 0 else f"car-search-constrained-fold{index}.json"
            record = json.loads((root / file).read_text())
            self.assertEqual(record["fold"], index)
            self.assertEqual(record["seed"], fixed["inner_seed"])
            self.assertEqual(record["fit_rows"], f["train_rows"])
            self.assertEqual(record["validation_rows"], f["validation_rows"])
            self.assertEqual(record["outer_test_rows"], f["test_rows"])
            self.assertEqual(record["fit_cap"], fixed["fits_per_fold"])
            for key in ("data_sha256", "split_sha256"):
                self.assertEqual(record[key], fixed[key])
            for arm in ("scaffold", "bare"):
                primary = record["primary"][arm].copy()
                self.assertLessEqual(len(primary["fits"]), FIT_CAP)
                self.assertLessEqual(len(primary["calls"]), CALL_CAP)
                score = primary.pop("test_balanced_accuracy")
                self.assertEqual(primary, record["replay"][arm])
                selected = primary["final"]
                if arm == "scaffold":
                    self.assertEqual(selected, f["selected"])
                    self.assertEqual(primary["fits"][selected]["sha256"], f["selected_sha256"])
                if selected is None:
                    self.assertEqual(score, 0)
                elif primary["fits"][selected]["sha256"] == f["selected_sha256"]:
                    self.assertEqual(score, f["test_balanced_accuracy"])
