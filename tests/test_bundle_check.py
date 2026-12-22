from hashlib import sha256
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from agentic_automl.bundle_check import MANIFEST, MODEL, check_bundle, installed_environment
from test_workflow import cli


class BundleCheckTest(unittest.TestCase):
    def test_real_export_can_be_checked_without_deserializing_and_detects_a_changed_copy(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "run"
            p = cli("run", "--goal", "Route parcels", "--csv", "examples/parcel-routing/training.csv",
                    "--target", "route", "--budget", 16, "--learners", "logistic", "--output", out)
            self.assertEqual(p.returncode, 0, p.stderr)
            model = out / MODEL
            manifest = json.loads((out / MANIFEST).read_text())
            self.assertEqual(manifest["model_sha256"], sha256(model.read_bytes()).hexdigest())
            with patch("joblib.load", side_effect=AssertionError("must not deserialize")):
                report = check_bundle(out, csv_path=Path("examples/parcel-routing/unlabeled.csv"))
            self.assertEqual(report["integrity"], "matches_manifest")
            self.assertEqual(report["installed_version_differences"], [])
            self.assertNotIn("length_cm", json.dumps(report))
            self.assertEqual(report["prediction_input"]["rows"], 2)
            self.assertEqual(report["prediction_input"]["status"], "matches_recorded_input_schema")
            checked_input = cli("check-bundle", "--bundle", out,
                                "--csv", "examples/parcel-routing/unlabeled.csv")
            self.assertEqual(checked_input.returncode, 0, checked_input.stderr)
            self.assertEqual(json.loads(checked_input.stdout), report)
            checked_input = cli("check-bundle", "--bundle", out,
                                "--csv", "examples/parcel-routing/training.csv")
            self.assertEqual(checked_input.returncode, 2)
            self.assertIn("unexpected columns: 1", checked_input.stderr)
            model.write_bytes(b"not even a pickle")
            changed = cli("check-bundle", "--bundle", out)
            self.assertEqual(changed.returncode, 2, changed.stderr)
            self.assertEqual(json.loads(changed.stdout)["integrity"], "mismatch")

    def test_bundle_checker_keeps_exact_column_spelling_from_real_export(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            train, future, out = (root / name for name in ("train.csv", "future.csv", "run"))
            for path, example in ((train, "training.csv"), (future, "unlabeled.csv")):
                original = (Path("examples/parcel-routing") / example).read_text()
                # Distinct CSV headers, even if some editors visually trim them.
                path.write_text(original.replace("length_cm,width_cm", " length_cm ,length_cm", 1))
            result = cli("run", "--goal", "Route parcels", "--csv", train, "--target", "route",
                         "--budget", 16, "--learners", "logistic", "--output", out)
            self.assertEqual(result.returncode, 0, result.stderr)
            manifest = json.loads((out / MANIFEST).read_text())
            self.assertEqual(manifest["input_columns"], [" length_cm ", "length_cm"])
            with patch("joblib.load", side_effect=AssertionError("must not deserialize")):
                checked = check_bundle(out, csv_path=future)
                self.assertEqual(checked["prediction_input"]["rows"], 2)
                future.write_text(future.read_text().replace(" length_cm ,", "length_cm,", 1))
                with self.assertRaisesRegex(ValueError, "unique column names"):
                    check_bundle(out, csv_path=future)

    def test_missing_hash_reports_unknown_and_version_mismatch_is_not_ignored(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root / MODEL).write_bytes(b"not a pickle")
            env = installed_environment()
            env["python"] = "older-runtime"
            (root / MANIFEST).write_text(json.dumps({"schema": 1, "model": MODEL, "environment": env}))
            report = check_bundle(root)
            self.assertEqual(report["integrity"], "not_recorded")
            self.assertEqual(report["installed_version_differences"],
                             [{"component": "python", "reason": "version_differs"}])

    def test_mixed_input_uses_manifest_order_and_exact_parser_without_loading(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            model = b"deliberately not a Joblib file"
            (root / MODEL).write_bytes(model)
            manifest = {"schema": 1, "model": MODEL, "environment": installed_environment(),
                        "model_sha256": sha256(model).hexdigest(),
                        "input_columns": ["weight", "surface"], "categorical_columns": ["surface"]}
            saved = root / MANIFEST
            saved.write_text(json.dumps(manifest))
            csv_path = root / "future.csv"
            csv_path.write_text("weight,surface\n12,private-label\n")
            with patch("joblib.load", side_effect=AssertionError("must not deserialize")):
                report = check_bundle(root, csv_path=csv_path)
                self.assertEqual(report["prediction_input"]["columns"], 2)
                self.assertNotIn("private-label", json.dumps(report))
                for data, message in (("surface,weight\npaper,12\n", "different order"),
                                      ("weight,surface\ninf,paper\n", "finite numbers"),
                                      ("weight,surface\n1, \n", "nonblank")):
                    csv_path.write_text(data)
                    with self.assertRaisesRegex(ValueError, message):
                        check_bundle(root, csv_path=csv_path)
                manifest["categorical_columns"] = ["not-a-feature"]
                saved.write_text(json.dumps(manifest))
                with self.assertRaisesRegex(ValueError, "no valid ordered"):
                    check_bundle(root, csv_path=csv_path)

    def test_rejects_ambiguous_manifest_before_checking_model_or_csv(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            model = b"not a pickle"
            (root / MODEL).write_bytes(model)
            manifest = {"schema": 1, "model": MODEL, "environment": installed_environment(),
                        "model_sha256": sha256(model).hexdigest()}
            clean = json.dumps(manifest)
            cases = (
                ('{"model":"alternative.joblib",'+clean[1:], "repeats a field"),
                (clean.replace('"python":', '"py\\u0074hon":"other","python":'), "repeats a field"),
                (clean[:-1]+',"unrecognized":NaN}', "non-JSON number"),
            )
            for raw, error in cases:
                with self.subTest(error=error):
                    self.assertNotEqual(raw, clean)
                    (root / MANIFEST).write_text(raw)
                    with patch("agentic_automl.bundle_check.model_sha256",
                               side_effect=AssertionError("must not read model")):
                        with self.assertRaisesRegex(ValueError, error):
                            check_bundle(root, csv_path=root / "not-opened.csv")
                    result = cli("check-bundle", "--bundle", root)
                    self.assertEqual(result.returncode, 2)
                    self.assertEqual(result.stdout, "")
                    self.assertIn(error, result.stderr)
                    self.assertNotIn("alternative.joblib", result.stderr)

    def test_changed_model_is_reported_before_opening_prediction_csv(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root / MODEL).write_bytes(b"changed")
            manifest = {"schema": 1, "model": MODEL, "environment": installed_environment(),
                        "model_sha256": sha256(b"original").hexdigest(), "input_columns": ["size"]}
            (root / MANIFEST).write_text(json.dumps(manifest))
            csv_path = root / "not present.csv"
            with patch("agentic_automl.bundle_check.check_prediction_input",
                       side_effect=AssertionError("must not use the next table")):
                report = check_bundle(root, csv_path=csv_path)
            self.assertEqual(report["integrity"], "mismatch")
            self.assertEqual(report["prediction_input"]["status"], "skipped_bundle_mismatch")
            result = cli("check-bundle", "--bundle", root, "--csv", csv_path)
            self.assertEqual(result.returncode, 2, result.stderr)
            self.assertEqual(json.loads(result.stdout), report)
            self.assertNotIn(str(csv_path), result.stderr)

    def test_unsupported_model_path_is_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root / MANIFEST).write_text('{"schema":1,"model":"../private"}')
            with self.assertRaisesRegex(ValueError, "expected a TrialPlot v1 manifest"):
                check_bundle(root)
