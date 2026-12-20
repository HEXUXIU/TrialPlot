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
            path.write_bytes(Path("examples/parcel-routing/training.csv").read_bytes())
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            goal = '--Examples: "large"; keep user wording'
            args = ("draft-csv", "--csv", path, "--goal=" + goal, "--target", "route",
                    "--output", output)
            draft = cli(*args)
            self.assertEqual(draft.returncode, 0, draft.stderr)
            proposal = json.loads(draft.stdout)
            self.assertEqual(proposal["goal"], goal)
            self.assertEqual(proposal["state"], "draft_not_started")
            self.assertEqual(proposal["training_labels"], 18)
            self.assertEqual(proposal["validation_examples"], 7)
            self.assertEqual(proposal["final_test_examples"], 7)
            self.assertEqual(list(Path(tmp).iterdir()), [path])
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), digest)

            invalid = cli(*args, "--budget", "999")
            self.assertEqual(invalid.returncode, 2)
            self.assertIn("choose a budget from 2 to 18", invalid.stderr)
            self.assertFalse(output.exists())
            result = cli(*proposal["run_arguments"])
            self.assertEqual(result.returncode, 0, result.stderr)
            report = json.loads(result.stdout)
            self.assertEqual(report["goal"], goal)
            self.assertEqual(report["label_budget"], proposal["training_labels"])
            self.assertEqual(report["validation_labels"], proposal["validation_examples"])
            self.assertEqual(report["test"]["size"], proposal["final_test_examples"])
            self.assertTrue((output / "model.joblib").is_file())
            rejected = cli(*args)
            self.assertEqual(rejected.returncode, 2)
            self.assertIn("existing paths are not overwritten", rejected.stderr)
