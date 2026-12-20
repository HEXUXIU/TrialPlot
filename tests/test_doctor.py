import json
import os
from pathlib import Path
import subprocess
import sys
import unittest

from agentic_automl.doctor import PACKAGES, diagnose


class TestDoctor(unittest.TestCase):
    def test_old_python_stops_before_imports(self):
        def fail(name):
            self.fail(name)

        self.assertEqual(diagnose((3, 9, 25), fail)["state"], "python_too_old")

    def test_missing_and_transitive_import_errors_are_distinct_without_private_details(self):
        attempted = []

        def probe(name):
            attempted.append(name)
            if name == "numpy":
                raise ModuleNotFoundError("private path", name="numpy")
            if name == "sklearn":
                raise ModuleNotFoundError("private name", name="something_else")
            if name == "joblib":
                raise OSError("private binary path")

        report = diagnose((3, 10, 0), probe)
        self.assertEqual(report["state"], "setup_needed")
        self.assertEqual(attempted, list(PACKAGES))
        self.assertEqual(report["unavailable"], [
            {"module": "numpy", "reason": "not_installed"},
            {"module": "sklearn", "reason": "could_not_import"},
            {"module": "joblib", "reason": "could_not_import"},
        ])
        self.assertNotIn("private", repr(report))

    def test_core_import_included(self):
        def probe(name):
            if name == "agentic_automl.core":
                raise ImportError("optional ABI problem")

        self.assertEqual(diagnose((3, 10, 0), probe)["state"], "setup_needed")

    def test_module_runs_with_and_without_site_packages(self):
        root = Path(__file__).resolve().parents[1]
        for flags, expected_code, state in [([], 0, "imports_ok"), (["-S"], 2, "setup_needed")]:
            with self.subTest(flags=flags):
                env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
                env.pop("PYTHONPATH", None)
                p = subprocess.run([sys.executable, "-B", *flags, "-m", "agentic_automl.doctor"],
                                   cwd=root, env=env, capture_output=True, text=True, timeout=30)
                self.assertEqual(p.returncode, expected_code, p.stderr)
                self.assertEqual(json.loads(p.stdout)["state"], state)
