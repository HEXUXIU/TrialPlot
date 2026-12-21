from hashlib import sha256
import json
from pathlib import Path
import random
import subprocess
import sys
import tempfile
import unittest

from audit_split_rows import row_digest
from score_committed_predictions import PREDICTIONS, REFERENCE, score


def sheet(protocol, rows, count=3):
    return json.dumps({"protocol": protocol, "class_count": count, "rows": rows}).encode()


class EvaluatorScoreTests(unittest.TestCase):
    actual = [[99, 0], [7, 1], [11, 2], [2, 2]]
    predicted = [[11, 1], [99, 0], [2, 2], [7, 1]]

    def score(self, actual, predicted, *, count=3, ref_pin=None, rows_pin=None, pred_pin=None):
        ref = sheet(REFERENCE, actual, count)
        pred = sheet(PREDICTIONS, predicted, count)
        return score(ref, pred,
                     ref_pin or sha256(ref).hexdigest(),
                     rows_pin or row_digest([r[0] for r in actual]),
                     expected_predictions=sha256(pred).hexdigest() if pred_pin is None else pred_pin)

    def test_joins_by_id_and_macro_averages(self):
        report = self.score(self.actual, self.predicted)
        self.assertEqual(report["balanced_accuracy_fraction"], "5/6")
        self.assertEqual(report["balanced_accuracy"], 5 / 6)
        self.assertNotIn("rows", report)

    def test_rejects_predictions_with_missing_extra_duplicate_or_invalid_ids(self):
        for pred in (self.predicted[:-1], self.predicted + [[0, 0]],
                     self.predicted[:-1] + [self.predicted[0]],
                     self.predicted[:-1] + [[7, True]],
                     self.predicted[:-1] + [[7, 3]]):
            with self.subTest(pred=pred), self.assertRaises(ValueError):
                self.score(self.actual, pred)

    def test_refuses_valid_but_changed_prediction_sheet(self):
        original = sha256(sheet(PREDICTIONS, self.predicted)).hexdigest()
        for replacements in (self.predicted[::-1], [[11, 2], *self.predicted[1:]]):
            with self.assertRaisesRegex(ValueError, "evaluator-recorded pin"):
                self.score(self.actual, replacements, pred_pin=original)
        with self.assertRaisesRegex(ValueError, "evaluator-recorded pin"):
            self.score(self.actual, self.predicted, pred_pin="")

    def test_cli_modified_sheet_returns_no_score(self):
        script = Path(__file__).with_name("score_committed_predictions.py")
        ref = sheet(REFERENCE, self.actual)
        original = sheet(PREDICTIONS, self.predicted)
        with tempfile.TemporaryDirectory() as tmp:
            reference, predictions = Path(tmp) / "reference.json", Path(tmp) / "predictions.json"
            reference.write_bytes(ref)
            predictions.write_bytes(original + b"\n")
            result = subprocess.run(
                [sys.executable, str(script), str(reference), str(predictions),
                 "--reference-sha256", sha256(ref).hexdigest(),
                 "--test-manifest-digest", row_digest([r[0] for r in self.actual]),
                 "--predictions-sha256", sha256(original).hexdigest()],
                capture_output=True, text=True, timeout=10,
            )
        self.assertEqual(result.returncode, 2)
        self.assertEqual(result.stdout, "")
        self.assertIn("evaluator-recorded pin", result.stderr)

    def test_rejects_wrong_pins_and_reference_missing_a_class(self):
        with self.assertRaisesRegex(ValueError, "independent pin"):
            self.score(self.actual, self.predicted, ref_pin="a" * 64)
        with self.assertRaisesRegex(ValueError, "ordered sealed test membership"):
            self.score(self.actual[::-1], self.predicted, rows_pin=row_digest([99, 7, 11, 2]))
        with self.assertRaisesRegex(ValueError, "every declared class"):
            self.score(self.actual, self.predicted, count=4)

    def test_matches_independent_balanced_accuracy_on_random_imbalanced_cases(self):
        import warnings
        from sklearn.metrics import balanced_accuracy_score
        rng = random.Random(11530)
        for _ in range(120):
            k, n = rng.randint(2, 7), rng.randint(20, 100)
            ids = rng.sample(range(1_000), n)
            actual = list(range(k)) + rng.choices(range(k), weights=range(1, k+1), k=n-k)
            predicted = rng.choices(range(k), k=n)
            shuffled = list(zip(ids, predicted))
            rng.shuffle(shuffled)
            result = self.score(list(zip(ids, actual)), shuffled, count=k)
            with warnings.catch_warnings():
                warnings.simplefilter("error")
                self.assertAlmostEqual(result["balanced_accuracy"],
                                       balanced_accuracy_score(actual, predicted), places=14)
