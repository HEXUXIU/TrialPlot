import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


class LabelPlanTest(unittest.TestCase):
    def invoke(self, path, *extra, method="representative"):
        return subprocess.run([sys.executable,"-m","agentic_automl","plan-labels",
                               "--csv",str(path),"--answer-column","answer","--feature-column","x",
                               "--budget","2","--method",method,*extra], capture_output=True,text=True)

    def test_record_positions_and_no_writes(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/"pool.csv"
            raw=b'x,answer,note\n-9,,"private\nline"\n-10, ,note\n-11,,note\n9,,note\n10,,note\n11,,note\n'
            path.write_bytes(raw)
            result=self.invoke(path)
            self.assertEqual(result.returncode,0,result.stderr)
            data=json.loads(result.stdout)
            self.assertEqual(data["csv_sha256"],hashlib.sha256(raw).hexdigest())
            self.assertFalse(data["training_started"])
            self.assertEqual({r["data_record"] for r in data["suggested_records"]},{2,5})
            self.assertEqual({r["starting_file_line"] for r in data["suggested_records"]},{4,7})
            self.assertEqual(result.stdout,self.invoke(path).stdout)
            self.assertNotIn("private",result.stdout)
            self.assertEqual(path.read_bytes(),raw)
            self.assertEqual(list(Path(directory).iterdir()),[path])

    def test_uniform_exact_unique_and_reproducible(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/"pool.csv"
            path.write_text("x,answer\n1,\n2,\n3,\n4,\n")
            result=self.invoke(path,method="uniform")
            self.assertEqual(result.returncode,0,result.stderr)
            self.assertEqual(result.stdout,self.invoke(path,method="uniform").stdout)
            rows=json.loads(result.stdout)["suggested_records"]
            self.assertEqual(len({r["data_record"] for r in rows}),2)

    def test_rejects_mixed_answers_duplicates_bad_numbers_and_budget(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/"pool.csv"
            for raw, message in (
                ("x,answer\n1,secretANSWER\n2,\n","answer already present"),
                ("x,answer\n0,\n-0,\n","identical measurements"),
                ("x,answer\n1,\nprivateVALUE,\n","finite number"),
                ("x,answer\n1,\n","not enough unanswered"),
                ("x,answer\n1e308,\n-1e308,\n","too large"),
            ):
                path.write_text(raw)
                result=self.invoke(path)
                self.assertEqual(result.returncode,2,result.stderr)
                self.assertIn(message,result.stderr)
                self.assertNotIn("secretANSWER",result.stderr)
                self.assertNotIn("privateVALUE",result.stderr)
                self.assertEqual(result.stdout,"")

    def test_no_answer_as_measurement(self):
        with tempfile.TemporaryDirectory() as directory:
            result=self.invoke(Path(directory)/"absent.csv","--feature-column","answer")
            self.assertEqual(result.returncode,2)
            self.assertIn("separate from the answer",result.stderr)


if __name__=="__main__":
    unittest.main()
