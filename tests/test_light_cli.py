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
