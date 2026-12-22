import json
from pathlib import Path
import tempfile
import unittest

import joblib
import numpy as np
from sklearn.dummy import DummyClassifier

from agentic_automl.core import compare_model_examples
from test_workflow import cli


class CompareModelTests(unittest.TestCase):
    def test_cli_uses_saved_rules_and_keeps_both_files_unchanged(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            review = root / "review.csv"
            review.write_text("measure,answer\n2,private-first\n3,private-first\n4,private-second\n")
            a, b = root / "a.joblib", root / "b.joblib"
            model = DummyClassifier(strategy="constant", constant="private-first").fit(
                np.array([[0], [1]]), ["private-first", "private-second"],
            )
            bundle = {"features": ["measure"], "model": model}
            joblib.dump(bundle, a)
            joblib.dump({**bundle, "binary_decision": {"positive_class_index": 1, "threshold": 0.0}}, b)
            args = ("compare-models", "--first", a, "--second", b, "--csv", review, "--target", "answer")
            snapshots = [p.read_bytes() for p in (a, b, review)]
            stopped = cli(*args)
            self.assertEqual(stopped.returncode, 2)
            self.assertIn("--trust-local-models", stopped.stderr)
            result = cli(*args, "--trust-local-models")
            self.assertEqual(result.returncode, 0, result.stderr)
            data = json.loads(result.stdout)
            self.assertEqual([data[k] for k in
                              ("both_matched", "first_only_matched", "second_only_matched", "neither_matched")],
                             [0, 2, 1, 0])
            self.assertEqual([c["support"] for c in data["per_class"]], [2, 1])
            self.assertNotIn("private-", result.stdout)
            located = cli(*args, "--trust-local-models", "--locate-differences")
            self.assertEqual(located.returncode, 0, located.stderr)
            detailed = json.loads(located.stdout)
            records = detailed.pop("review_locations")
            self.assertEqual(records["different_answers"], {"total": 3, "first_record_numbers": [1, 2, 3]})
            self.assertEqual(records["first_only_matched"], {"total": 2, "first_record_numbers": [1, 2]})
            self.assertEqual(records["second_only_matched"], {"total": 1, "first_record_numbers": [3]})
            self.assertEqual(records["both_incorrect"], {"total": 0, "first_record_numbers": []})
            self.assertNotIn("private-", located.stdout)
            self.assertEqual(detailed, data)
            self.assertEqual(snapshots, [p.read_bytes() for p in (a, b, review)])

    def test_rejects_mismatched_features_types_and_classes_before_reading(self):
        a = DummyClassifier().fit([[0], [1]], ["a", "b"])
        c = DummyClassifier().fit([[0], [1]], ["a", "c"])
        first = {"features": ["fx"], "model": a}
        second = ({"features": ["private"], "model": a},
                  {**first, "categorical_columns": ["fx"]}, {**first, "model": c})
        for other in second:
            with self.subTest(other=other), self.assertRaisesRegex(ValueError, "requires"):
                compare_model_examples(Path("should-not-read.csv"), "answer", first, other)

    def test_same_model_records_both_kinds_of_agreement_and_missing_class(self):
        model = DummyClassifier(strategy="constant", constant="a").fit([[0], [1], [2]], ["a", "b", "c"])
        bundle = {"features": ["x"], "model": model}
        with tempfile.TemporaryDirectory() as tmp:
            review = Path(tmp) / "review.csv"
            review.write_text("x,reply\n2,a\n3,b\n")
            data = compare_model_examples(review, "reply", bundle, bundle)
        self.assertEqual(data["both_matched"], 1)
        self.assertEqual(data["neither_matched"], 1)
        self.assertEqual(data["per_class"][2]["support"], 0)

    def test_multiclass_lists_can_overlap_and_are_bounded(self):
        models = [DummyClassifier(strategy="constant", constant=label).fit(
                  [[0], [1], [2]], ["private-A", "private-B", "private-C"])
                  for label in ("private-A", "private-B")]
        with tempfile.TemporaryDirectory() as tmp:
            review = Path(tmp) / "review.csv"
            review.write_text('x,answer\n" 1\n ",private-A\n' + '2,private-C\n' * 25)
            bundles = [{"features": ["x"], "model": m} for m in models]
            data = compare_model_examples(review, "answer", *bundles, locate_differences=True)
        locations = data["review_locations"]
        self.assertEqual(locations["different_answers"], {
            "total": 26, "first_record_numbers": list(range(1, 21))})
        self.assertEqual(locations["both_incorrect"], {
            "total": 25, "first_record_numbers": list(range(2, 22))})
        self.assertEqual(locations["first_only_matched"], {
            "total": 1, "first_record_numbers": [1]})
        self.assertEqual(locations["second_only_matched"], {
            "total": 0, "first_record_numbers": []})
        self.assertEqual(data["neither_matched"], 25)
        self.assertNotIn("private-", json.dumps(data))

    def test_conflicting_input_evidence_does_not_change_pair_scores(self):
        model = DummyClassifier(strategy="constant", constant="private-a").fit(
            [[0], [1], [2]], ["private-a", "private-b", "private-c"])
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            review = root / "review.csv"
            review.write_text('x,answer\n" -0\n ",private-a\n0.0,private-a\n0,private-b\n'
                              '0,private-c\n3,private-b\n')
            saved = root / "model.joblib"
            joblib.dump({"features": ["x"], "model": model}, saved)
            args = ("compare-models", "--first", saved, "--second", saved, "--csv", review,
                    "--target", "answer", "--trust-local-models", "--locate-differences")
            original = cli(*args)
            located = cli(*args, "--locate-conflicts")
            self.assertEqual(original.returncode, 0, original.stderr)
            self.assertEqual(located.returncode, 0, located.stderr)
            self.assertNotIn("private-", located.stdout)
            report = json.loads(located.stdout)
            evidence = report.pop("input_evidence")
            self.assertEqual(report, json.loads(original.stdout))
            self.assertEqual(evidence["first_conflicting_record_pairs"], [[1, 3]])
            self.assertEqual(evidence["distinct_inputs"], 2)
            self.assertEqual(evidence["repeated_input_records"], 3)
            self.assertEqual(evidence["inputs_with_conflicting_expectations"], 1)
            self.assertEqual(evidence["identical_input_limit"]["max_matching_records"], 3)
            self.assertEqual(evidence["identical_input_limit"]["unavoidable_mismatches"], 2)
