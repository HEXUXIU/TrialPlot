import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from test_workflow import cli


class CSVProposalTest(unittest.TestCase):
    def test_draft_never_runs_and_can_be_executed_after_review(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "my first model"
            path = Path(tmp) / "measurements to review.csv"
            original = Path("examples/parcel-routing/training.csv").read_bytes()
            path.write_bytes(original)
            digest = hashlib.sha256(original).hexdigest()
            goal = '--Examples: "large"; keep user wording'
            args = ("draft-csv", "--csv", path, "--goal=" + goal, "--target", "route",
                    "--output", output)
            draft = cli(*args)
            self.assertEqual(draft.returncode, 0, draft.stderr)
            proposal = json.loads(draft.stdout)
            self.assertEqual(proposal["goal"], goal)
            self.assertEqual(proposal["state"], "draft_not_started")
            self.assertEqual(proposal["csv_snapshot_sha256"], digest)
            self.assertEqual(proposal["training_labels"], 18)
            self.assertEqual(proposal["validation_examples"], 7)
            self.assertEqual(proposal["final_test_examples"], 7)
            self.assertEqual(list(Path(tmp).iterdir()), [path])
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), digest)

            invalid = cli(*args, "--budget", "999")
            self.assertEqual(invalid.returncode, 2)
            self.assertIn("choose a budget from 2 to 18", invalid.stderr)
            self.assertFalse(output.exists())
            path.write_bytes(original.replace(b"12,8,standard", b"13,8,standard", 1))
            changed = cli(*proposal["run_arguments"])
            self.assertEqual(changed.returncode, 2)
            self.assertIn("CSV has changed since this draft", changed.stderr)
            self.assertFalse(output.exists())
            path.write_bytes(original)
            result = cli(*proposal["run_arguments"])
            self.assertEqual(result.returncode, 0, result.stderr)
            report = json.loads(result.stdout)
            self.assertEqual(report["goal"], goal)
            self.assertEqual(report["source"]["csv_snapshot_sha256"], digest)
            self.assertEqual(report["label_budget"], proposal["training_labels"])
            self.assertEqual(report["validation_labels"], proposal["validation_examples"])
            self.assertEqual(report["test"]["size"], proposal["final_test_examples"])
            self.assertTrue((output / "model.joblib").is_file())
            rejected = cli(*args)
            self.assertEqual(rejected.returncode, 2)
            self.assertIn("existing paths are not overwritten", rejected.stderr)


    def test_parser_consumes_the_verified_snapshot_not_a_second_file_read(self):
        from unittest.mock import patch
        from agentic_automl import core

        original = Path("examples/parcel-routing/training.csv").read_bytes()
        digest = hashlib.sha256(original).hexdigest()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "data.csv"
            output = Path(tmp) / "run"
            path.write_bytes(original)
            original_snapshot = core._csv_snapshot

            def snapshot_then_replace(path):
                result = original_snapshot(path)
                path.write_bytes(b"not the approved file")
                return result

            with patch.object(core, "_csv_snapshot", side_effect=snapshot_then_replace) as snapshot:
                report = core.run("demo", None, path, "route", output, 16, 16, 17,
                                  "critic", ("logistic",), expected_csv_sha256=digest)
            self.assertEqual(snapshot.call_count, 1)
            self.assertEqual(report["rows"], 32)
            self.assertEqual(report["source"]["csv_snapshot_sha256"], digest)
