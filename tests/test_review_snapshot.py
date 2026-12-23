import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import joblib
import numpy as np
from sklearn.dummy import DummyClassifier

from agentic_automl.core import check_model_examples, compare_model_examples, reviewed_csv_snapshot
from test_workflow import cli


class ReviewSnapshotTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.csv = self.root / "examples.csv"
        self.csv.write_text("x,answer\n1,a\n2,b\n")
        self.digest = hashlib.sha256(self.csv.read_bytes()).hexdigest()
        self.bundle = {"features": ["x"], "model": DummyClassifier(strategy="constant", constant="a").fit(
            np.array([[0], [1]]), ["a", "b"])}
        self.model = self.root / "model.joblib"
        joblib.dump(self.bundle, self.model)

    def args(self, command, model=None):
        model = self.model if model is None else model
        shared = ("--csv", self.csv, "--target", "answer")
        if command == "check-model":
            return (command, "--model", model, "--trust-local-model", *shared)
        return (command, "--first", model, "--second", model, "--trust-local-models", *shared)

    def test_exact_match_does_not_change_scores_or_files(self):
        before = [p.read_bytes() for p in (self.csv, self.model)]
        for command in ("check-model", "compare-models"):
            normal = cli(*self.args(command))
            verified = cli(*self.args(command), "--expected-csv-sha256", self.digest)
            self.assertEqual(normal.returncode, 0, normal.stderr)
            self.assertEqual(verified.returncode, 0, verified.stderr)
            actual = json.loads(verified.stdout)
            self.assertEqual(actual.pop("review_csv_sha256"), self.digest)
            self.assertEqual(actual, json.loads(normal.stdout))
        self.assertEqual(before, [p.read_bytes() for p in (self.csv, self.model)])

    def test_changed_or_invalid_digest_stops_before_model_load(self):
        self.csv.write_text("x,answer\n1,b\n2,b\n")
        for command in ("check-model", "compare-models"):
            # The missing model makes the ordering observable: CSV mismatch
            # should be diagnosed before attempting to deserialize anything.
            for digest, message in ((self.digest, "changed since you checked"),
                                    ("x", "64 lowercase"), ("", "64 lowercase")):
                result = cli(*self.args(command, self.root / "missing.joblib"),
                             "--expected-csv-sha256", digest)
                self.assertEqual(result.returncode, 2, result.stderr)
                self.assertEqual(result.stdout, "")
                self.assertIn(message, result.stderr)
                self.assertNotIn("missing.joblib", result.stderr)

    def test_scoring_uses_the_same_snapshot_not_reopened_path(self):
        snapshot = reviewed_csv_snapshot(self.csv, self.digest)
        self.csv.write_text("x,answer\n1,b\n2,b\n")
        # The score uses the checked snapshot even after an edit occurs.
        self.assertEqual(check_model_examples(self.csv, "answer", self.bundle, snapshot=snapshot)["matched"], 1)
        self.assertEqual(check_model_examples(self.csv, "answer", self.bundle)["matched"], 0)
        self.csv.unlink()
        self.assertEqual(compare_model_examples(self.csv, "answer", self.bundle, self.bundle,
                                                snapshot=snapshot)["both_matched"], 1)
