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
                report = check_bundle(out)
            self.assertEqual(report["integrity"], "matches_manifest")
            self.assertEqual(report["installed_version_differences"], [])
            self.assertNotIn("length_cm", json.dumps(report))
            model.write_bytes(b"not even a pickle")
            changed = cli("check-bundle", "--bundle", out)
            self.assertEqual(changed.returncode, 2, changed.stderr)
            self.assertEqual(json.loads(changed.stdout)["integrity"], "mismatch")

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

    def test_unsupported_model_path_is_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root / MANIFEST).write_text('{"schema":1,"model":"../private"}')
            with self.assertRaisesRegex(ValueError, "expected a TrialPlot v1 manifest"):
                check_bundle(root)
