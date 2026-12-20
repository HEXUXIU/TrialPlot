from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import openml_task3_pilot as pilot


class Task3Test(unittest.TestCase):
    def test_parser_skips_unselected_rows_and_preserves_ids(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "one.arff"
            p.write_text("@data\n'TRAIN',1,0,0\n'MALFORMED\n\n'TEST',2,0,0\n")
            self.assertEqual(list(pilot.arff_rows(p, {0, 2})),
                             [(0, ["TRAIN", "1", "0", "0"]), (2, ["TEST", "2", "0", "0"])])

    def test_duplicate_split_is_rejected_even_when_sets_cover_all_rows(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "splits.arff"
            p.write_text("@data\nTRAIN,0,0,0\nTRAIN,0,0,0\nTEST,1,0,0\n")
            with patch.object(pilot, "ROWS", 2), self.assertRaisesRegex(ValueError, "duplicate"):
                pilot.load_fold(p)

    def test_wrong_pin_rejected_before_model_fit(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "bad.arff"
            p.write_text("@data\n")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                pilot.run(p, p)
