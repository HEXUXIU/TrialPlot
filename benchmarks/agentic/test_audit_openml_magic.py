import unittest
from pathlib import Path
import json

from audit_openml_magic import id_control


class MagicAuditTest(unittest.TestCase):
    def test_cutoff_uses_only_training_labels(self):
        ids = [2, 3, 7, 8]
        training, test = [0, 3], [1, 2]
        self.assertEqual(id_control(ids, ["g", "g", "h", "h"], training, test),
                         {"train_midpoint_twice": 10, "test_id_only_correct": 2})
        self.assertEqual(id_control(ids, ["g", "h", "g", "h"], training, test),
                         {"train_midpoint_twice": 10, "test_id_only_correct": 0})
        with self.assertRaisesRegex(ValueError, "does not separate"):
            id_control(ids, ["h", "g", "h", "g"], training, test)

    def test_archived_counts_report_ablation_and_split_overlap_separately(self):
        doc = json.loads(Path(__file__).with_name("openml-magic-audit.json").read_text())
        self.assertEqual(doc["measurement_columns"], 10)
        self.assertEqual(doc["source_answer_switches"], 1)
        self.assertEqual(sum(f["test_id_only_correct"] for f in doc["folds"]), 19019)
        self.assertEqual(sum(f["test_rows_seen"] for f in doc["folds"]), 212)
