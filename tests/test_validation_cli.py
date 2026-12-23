import json
from pathlib import Path
import tempfile
import unittest

from test_workflow import cli


class ValidationLimitsCLI(unittest.TestCase):
    def test_reviewed_limits_are_carried_into_local_run(self):
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp) / "run"
            data = Path("examples/parcel-routing/training.csv")
            limits = ("--validation-max-misses", 0, "--validation-max-false-alarms", 0)
            common = ("--goal", "Route invented parcels", "--csv", data, "--target", "route",
                      "--output", dest, "--budget", 16, "--positive-class", "oversize",
                      "--false-negative-cost", 3, "--max-misses", 0, "--max-false-alarms", 0)
            draft = cli("draft-csv", *common, *limits)
            self.assertEqual(draft.returncode, 0, draft.stderr)
            result = json.loads(draft.stdout)
            self.assertIn("--validation-max-misses=0", result["run_arguments"])
            self.assertIn("--validation-max-false-alarms=0", result["run_arguments"])
            self.assertEqual(result["validation_examples"], 7)
            self.assertFalse(dest.exists())
            run = cli(*result["run_arguments"])
            self.assertEqual(run.returncode, 0, run.stderr)
            report = json.loads(run.stdout)["binary_decision"]
            val = report["validation_constraints"]
            self.assertEqual((val["false_negatives"], val["false_positives"]), (0, 0))
            self.assertEqual((val["actual_positives"], val["actual_negatives"]), (4, 3))
            self.assertEqual(val["predicted_positives"], 4)
            self.assertEqual(report["acceptance"]["false_negatives"]["out_of"], 3)
            self.assertTrue((dest / "model.joblib").is_file())

    def test_infeasible_rule_neither_publishes_a_bundle_nor_reports_a_score(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dest, data = root / "run", root / "data.csv"
            data.write_text("x,target\n" + "".join(f"{i},{i % 2}\n" for i in range(64)))
            common = ("--goal", "interleaved", "--csv", data, "--output", dest, "--budget", 16,
                      "--positive-class", "1", "--false-negative-cost", 3)
            partial = cli("draft-csv", *common, "--validation-max-misses", 0)
            self.assertEqual(partial.returncode, 2)
            self.assertIn("must be used together", partial.stderr)
            self.assertFalse(dest.exists())
            result = cli("run", *common, "--learners", "logistic",
                         "--validation-max-misses", 0, "--validation-max-false-alarms", 0)
            self.assertEqual(result.returncode, 2)
            self.assertIn("no cutoff meets the error limits on these validation examples", result.stderr)
            self.assertRegex(result.stderr, r"fewest misses [1-9]\d*/\d+")
            self.assertRegex(result.stderr, r"fewest false alarms [1-9]\d*/\d+")
            self.assertIn("Limits unchanged; no final score or model bundle.", result.stderr)
            self.assertEqual(result.stdout, "")
            self.assertFalse(dest.exists())
