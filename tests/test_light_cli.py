import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


class LightCLITest(unittest.TestCase):
    def test_header_preview_works_without_science_imports_or_body_decode(self):
        with tempfile.TemporaryDirectory() as td:
            csv = Path(td) / "examples.csv"
            csv.write_bytes(b'\xef\xbb\xbf"first, one","two\rline"\r\xffbad data')
            program = """
import sys
class BlockML:
    def find_spec(self, name, *args):
        if name.split(".")[0] in {"numpy", "scipy", "sklearn", "joblib", "pandas", "threadpoolctl"}:
            raise AssertionError(f"unnecessary import: {name}")
sys.meta_path.insert(0, BlockML())
from agentic_automl.__main__ import main
main()
"""
            r = subprocess.run([sys.executable, "-c", program, "check-csv", "--header-only",
                                "--csv", str(csv)], text=True, capture_output=True, check=True)
            self.assertEqual(json.loads(r.stdout), {"columns": ["first, one", "two\rline"]})
            self.assertEqual(r.stderr, "")

    def test_full_preflight_does_not_load_training_libraries(self):
        source = Path(__file__).resolve().parents[1] / "examples/parcel-routing/training.csv"
        program = """
import sys
TRAINING = {"sklearn.datasets", "sklearn.ensemble"}
class BlockTraining:
    def find_spec(self, name, *args):
        if name in TRAINING:
            raise AssertionError(f"unnecessary training import: {name}")
sys.meta_path.insert(0, BlockTraining())
from agentic_automl.__main__ import main
main()
"""
        r = subprocess.run([sys.executable, "-c", program, "check-csv",
                            "--csv", str(source), "--target", "route"],
                           text=True, capture_output=True, check=True)
        self.assertEqual(json.loads(r.stdout)["rows"], 32)
        self.assertEqual(r.stderr, "")

    def test_preflight_memory_failure_is_actionable_and_has_no_partial_report(self):
        program = """
import sys
import types
def check_csv(*args, **kwargs):
    raise MemoryError("private-input.csv: allocation of 8192000 bytes")
sys.modules["agentic_automl.core"] = types.SimpleNamespace(check_csv=check_csv)
from agentic_automl.__main__ import main
main()
"""
        r = subprocess.run(
            [sys.executable, "-c", program, "check-csv", "--csv", "private-input.csv"],
            text=True, capture_output=True, timeout=10,
        )
        self.assertEqual(r.returncode, 2)
        self.assertEqual(r.stdout, "")
        self.assertEqual(r.stderr, "error: Not enough memory to finish checking this file. "
                         "No training was started. Try again with more available memory, "
                         "or check a smaller copy as a separate trial.\n")

    def test_invalid_goal_or_plan_needs_no_training_imports(self):
        program = """
import sys
class BlockML:
    def find_spec(self, name, *args):
        if name == "agentic_automl.core" or name.split(".")[0] in {
            "numpy", "scipy", "sklearn", "joblib", "pandas", "threadpoolctl",
        }:
            raise AssertionError(f"unnecessary import: {name}")
sys.meta_path.insert(0, BlockML())
from agentic_automl.__main__ import main
main()
"""
        with tempfile.TemporaryDirectory() as td:
            plan = Path(td) / "plan.json"
            out = Path(td) / "never"
            plan.write_text('{"dataset":"digits","strategy":"critic","strategy":"random"}')
            for args, message in ((["--goal", " "], "goal must be"),
                                  (["--goal", "test", "--plan", str(plan)], "plan repeats a field")):
                with self.subTest(message=message):
                    r = subprocess.run([sys.executable, "-c", program, "run", "--output", str(out), *args],
                                       text=True, capture_output=True, timeout=10)
                    self.assertEqual(r.returncode, 2, r.stderr)
                    self.assertIn(message, r.stderr)
                    self.assertEqual(r.stdout, "")
                    self.assertFalse(out.exists())


    def test_numeric_preparation_needs_no_science_imports(self):
        program = """
import sys
class BlockML:
    def find_spec(self, name, *args):
        if name == "agentic_automl.core" or name.split(".")[0] in {
            "numpy", "scipy", "sklearn", "joblib", "pandas", "threadpoolctl",
        }:
            raise AssertionError(f"unnecessary import: {name}")
sys.meta_path.insert(0, BlockML())
def audit(event, args):
    if event.startswith("socket."):
        raise AssertionError("unnecessary network")
sys.addaudithook(audit)
from agentic_automl.__main__ import main
main()
"""
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "numeric.csv"
            path.write_text("x,y\n" + "".join(f"{i},{i/3}\n" for i in range(20)))
            r = subprocess.run([sys.executable, "-c", program, "check-numeric-target",
                                "--csv", str(path), "--target", "y", "--feature-column", "x"],
                               text=True, capture_output=True, check=True, timeout=10)
            report = json.loads(r.stdout)
            self.assertFalse(report["training_started"])
            self.assertEqual((report["training_pool_records"], report["validation_records"],
                              report["review_records"]), (12,4,4))
            self.assertEqual(list(Path(td).iterdir()),[path])

    def test_numeric_repeat_summary_needs_no_training_dependencies_or_network(self):
        with tempfile.TemporaryDirectory() as td:
            source = Path(td) / "repeats.csv"
            source.write_text("x,y\n1,0\n1,8\n")
            program = """
import sys
class BlockML:
    def find_spec(self, name, *args):
        if name.split(".")[0] in {"numpy", "scipy", "sklearn", "joblib", "pandas", "threadpoolctl"}:
            raise AssertionError(f"unnecessary import: {name}")
sys.meta_path.insert(0, BlockML())
def audit(event, args):
    if event.startswith("socket."):
        raise AssertionError(event)
sys.addaudithook(audit)
from agentic_automl.__main__ import main
main()
"""
            r = subprocess.run([sys.executable, "-c", program, "check-numeric-repeats",
                                "--csv", str(source), "--target", "y", "--feature-column", "x"],
                               text=True, capture_output=True, check=True)
            self.assertEqual(json.loads(r.stdout)["observed_error_lower_bounds"],
                             {"mae":4.,"max_absolute_error":4.})
            self.assertEqual(r.stderr,"")
