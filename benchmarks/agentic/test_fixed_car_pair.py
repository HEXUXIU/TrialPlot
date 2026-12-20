import json
from pathlib import Path
import tempfile
import unittest

from fixed_car_pair import choose, load_fold, run


class FixedCarPairTest(unittest.TestCase):
    def test_chooser_is_not_affected_by_dictionary_insertion_order(self):
        self.assertEqual(choose({"tree8": .9, "tree3": .9}), "tree3")
        self.assertEqual(choose({"tree3": .9, "tree8": .9001}), "tree8")

    def test_fold_loader_accepts_only_requested_repeat_zero_fold(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "folds.arff"
            p.write_text("@data\nTRAIN,0,0,0\nTEST,1,0,0\n"
                         "TRAIN,1,0,1\nTEST,0,0,1\nTRAIN,0,1,1\nTEST,1,1,1\n")
            self.assertEqual(load_fold(p, expected_rows=2), ({0}, {1}))
            self.assertEqual(load_fold(p, expected_rows=2, fold_id=1), ({1}, {0}))
            with self.assertRaisesRegex(ValueError, "invalid official"):
                load_fold(p, expected_rows=2, fold_id=2)
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                run(p, p)

    def test_saved_control_matches_the_scaffold_artifact_only_on_common_fold(self):
        root = Path(__file__).parent
        fixed = json.loads((root / "car-fixed-pair.json").read_text())
        scaffold = json.loads((root / "car-search-constrained.json").read_text())["primary"]["scaffold"]
        common = fixed["folds"][0]
        self.assertEqual(common["fold"], 0)
        self.assertEqual(common["selected"], scaffold["final"])
        self.assertEqual(common["selected_sha256"], scaffold["fits"][scaffold["final"]]["sha256"])
        self.assertEqual(common["test_balanced_accuracy"], scaffold["test_balanced_accuracy"])
        self.assertEqual(fixed["language_model_calls"], 0)
