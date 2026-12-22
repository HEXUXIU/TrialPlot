import csv
from pathlib import Path
import tempfile
import unittest

from agentic_automl.core import _read_csv, read_csv
from agentic_automl.csv_header import count_csv_blanks
from test_workflow import cli


class CSVInputTest(unittest.TestCase):
    def test_valid_quoted_multiline_fields_and_crlf_still_parse(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "valid.csv"
            p.write_bytes(b'\xef\xbb\xbfx,target\r\n1,"line one\r\nline two"\r\n2,"a ""quote"""\r\n')
            features, labels, columns = read_csv(p, "target")
            self.assertEqual(columns, ["x"])
            self.assertEqual(features.tolist(), [[1.0], [2.0]])
            self.assertEqual(labels.tolist(), ["line one\r\nline two", 'a "quote"'])

    def test_broken_quotes_never_create_a_training_bundle_or_echo_records(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "broken.csv"
            out = Path(tmp) / "run"
            with p.open("w", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow(["x", "target"])
                writer.writerows((i, "other" if i % 2 else "ok") for i in range(32))
            good = p.read_bytes()
            for broken in (b'32,"private multi\nline', b'32,"private"bad\n'):
                p.write_bytes(good + broken)
                for command in (
                    ("check-csv", "--csv", p),
                    ("draft-csv", "--csv", p, "--goal", "demo", "--output", out),
                    ("run", "--csv", p, "--goal", "demo", "--output", out, "--budget", 10),
                ):
                    with self.subTest(command=command[0], broken=broken):
                        proc = cli(*command)
                        self.assertEqual(proc.returncode, 2, proc.stderr)
                        self.assertIn("record starting at line 34 cannot be parsed", proc.stderr)
                        self.assertNotIn("private", proc.stderr)
                        self.assertFalse(out.exists())
                        self.assertEqual(proc.stdout, "")

    def test_diagnostics_use_physical_line_after_quoted_records(self):
        prefix = b'x,group,target\r\n1,g,"first\r\nsecond"\r\n2,g,"third\r\nfourth"\r\n'
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "diagnostic.csv"
            for tail, reason in (
                (b"3\r\n", ": wrong field count"),
                (b"private,g,X\r\n", ", column 1: feature values must be finite numbers"),
                (b"3,g,\r\n", ": missing label"),
                (b"3,,X\r\n", ": missing group ID"),
            ):
                with self.subTest(reason=reason):
                    p.write_bytes(prefix + tail)
                    with self.assertRaisesRegex(ValueError, f"starting at line 6{reason}") as error:
                        _read_csv(p, "target", group_column="group")
                    self.assertNotIn("private", str(error.exception))
            p.write_bytes(prefix + b"3\r\n")
            with self.assertRaisesRegex(ValueError, "starting at line 6: wrong field count"):
                count_csv_blanks(p, "target")

    def test_non_utf8_gets_export_hint(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "encoding.csv"
            p.write_bytes(b"x,target\n1,\xff\n")
            with self.assertRaisesRegex(ValueError, "export it as UTF-8"):
                read_csv(p, "target")
