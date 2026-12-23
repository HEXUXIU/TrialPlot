from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from test_workflow import cli


class TrainingConflictLocationTest(unittest.TestCase):
    def test_reports_logical_records_for_label_or_group_conflict(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "samples.csv"
            output = Path(tmp) / "no training"
            common = ("--csv", path, "--target", "answer", "--ignore-column", "notes",
                      "--group-column", "specimen")
            for typed in (False, True):
                category = ("--categorical-column", "shape") if typed else ()
                identical = "secret-shape" if typed else "2"
                other = "other-shape" if typed else "3"
                for label_conflict in (False, True):
                    with self.subTest(typed=typed, label_conflict=label_conflict):
                        group = "specimen-private-a" if label_conflict else "specimen-private-b"
                        answer = "secret-b" if label_conflict else "secret-a"
                        path.write_text(
                            "x,shape,notes,specimen,answer\n"
                            f'-0,{identical},"secret\nnotes",specimen-private-a,secret-a\n'
                            f"1,{other},other,specimen-private-c,secret-b\n"
                            f"0.0,{identical},other,{group},{answer}\n"
                        )
                        command = ("draft-csv", "--goal", "check inputs", "--output", output)
                        result = cli(*command, *common, *category)
                        self.assertEqual(result.returncode, 2, result.stderr)
                        self.assertIn("conflicting labels" if label_conflict else "span different groups",
                                      result.stderr)
                        self.assertIn("data records 1 and 3 (excluding the header)", result.stderr)
                        self.assertNotIn("secret", result.stderr)
                        self.assertNotIn("specimen-private", result.stderr)
                        self.assertEqual(result.stdout, "")
                        self.assertFalse(output.exists())
