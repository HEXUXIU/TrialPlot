import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from agentic_automl.csv_header import count_csv_blanks


def cli(*args):
    return subprocess.run([sys.executable, "-m", "agentic_automl", "check-csv", *map(str, args)],
                          text=True, capture_output=True)


class BlankColumnTest(unittest.TestCase):
    def test_reports_only_counts_and_does_not_change_input(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "test.csv"
            raw = '\ufeff"test,value",notes\r\n0,secret\r\n,"a\r\nb"\r\n"  ",secret\r\nna,secret\r\n?,secret\r\n,secret\r\n'.encode()
            p.write_bytes(raw)
            proc = cli("--csv", p, "--blank-column", "test,value")
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertEqual(json.loads(proc.stdout), {"rows": 6, "blank_rows": 3})
            self.assertEqual(proc.stderr, "")
            self.assertEqual(p.read_bytes(), raw)
            self.assertEqual(list(Path(d).iterdir()), [p])

    def test_no_partial_report_on_invalid_records(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "test.csv"
            for raw, msg in [
                (b"x,n\n,secret\nnot-a-two-field-row\n", "wrong field count"),
                (b"x,n\n,secret\n\xff", "not valid UTF-8"),
                (b'x,n\n,"secret', "cannot be parsed"),
                (b"x,x\n0,1", "unique column"),
            ]:
                with self.subTest(msg=msg):
                    p.write_bytes(raw)
                    proc = cli("--csv", p, "--blank-column", "x")
                    self.assertEqual(proc.returncode, 2)
                    self.assertEqual(proc.stdout, "")
                    self.assertIn(msg, proc.stderr)
                    self.assertNotIn("secret", proc.stderr)

    def test_header_only_file_and_named_column(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "test.csv"
            p.write_bytes(b"x,n")
            self.assertEqual(count_csv_blanks(p, "n"), {"rows": 0, "blank_rows": 0})
            with self.assertRaisesRegex(ValueError, "existing CSV column"):
                count_csv_blanks(p, "private unknown name")
            with patch("agentic_automl.csv_header.MAX_CSV_BYTES", 2):
                with self.assertRaisesRegex(ValueError, "at most 2 bytes"):
                    count_csv_blanks(p, "n")

    def test_rejects_unrelated_modes_or_training_settings_before_read(self):
        args = ("--csv", "not-opened.csv", "--blank-column", "x")
        for extra in [("--header-only",), ("--group-summary",), ("--seed", "17"),
                      ("--target", "x"), ("--ignore-column", "n")]:
            proc = cli(*args, *extra)
            self.assertEqual(proc.returncode, 2)
            self.assertNotIn("local file", proc.stderr)


if __name__ == "__main__":
    unittest.main()
