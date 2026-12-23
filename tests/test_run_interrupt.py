"""Check interruption once output staging has actually begun."""
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


class RunInterruptTest(unittest.TestCase):
    def test_interrupt_during_model_write_leaves_no_bundle_or_traceback(self):
        hook = """
import runpy
import signal
from unittest.mock import patch

# Background launchers may inherit SIG_IGN. Recreate an interactive
# Python process's SIGINT handler before testing the product's cleanup.
signal.signal(signal.SIGINT, signal.default_int_handler)

def interrupted_dump(bundle, path):
    assert path.parent.is_dir()
    path.write_bytes(b"incomplete")
    signal.raise_signal(signal.SIGINT)
    raise AssertionError("interrupt did not stop the write")

with patch("joblib.dump", side_effect=interrupted_dump):
    runpy.run_module("agentic_automl", run_name="__main__", alter_sys=True)
"""
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            out = root / "trial"
            existing = root / "notes.txt"
            existing.write_bytes(b"unchanged")
            args = [sys.executable, "-c", hook, "run", "--goal", "Route parcels",
                    "--csv", "examples/parcel-routing/training.csv", "--target", "route",
                    "--budget", "16", "--batch-size", "16", "--learners", "logistic",
                    "--output", str(out)]
            result = subprocess.run(args, capture_output=True, text=True, timeout=30)
            self.assertEqual(result.returncode, 130, result.stderr)
            self.assertEqual(result.stdout, "")
            self.assertIn("Trial interrupted", result.stderr)
            self.assertIn("No retry was started", result.stderr)
            self.assertNotIn("Traceback", result.stderr)
            self.assertNotIn(work, result.stderr)
            self.assertEqual(list(root.iterdir()), [existing])
            self.assertEqual(existing.read_bytes(), b"unchanged")
