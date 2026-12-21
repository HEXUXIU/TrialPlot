from pathlib import Path
import json
import unittest

from audit_openml_letter import overlap


class LetterAuditTest(unittest.TestCase):
    def test_counts_test_records_not_training_matches(self):
        vectors = [(1,), (1,), (1,), (2,), (1,), (1,), (3,), (2,)]
        labels = ["A", "A", "B", "C", "A", "C", "A", "C"]
        self.assertEqual(overlap(vectors, labels, range(4), range(4, 8)),
                         {"test_rows_seen": 3, "test_rows_same_answer_seen": 2,
                          "test_rows_different_answer_seen": 2})

    def test_pinned_audit_distinguishes_two_splits(self):
        report = json.loads(Path(__file__).with_name("openml-letter-audit.json").read_text())
        self.assertTrue(report["source_record_multiset_matches"])
        self.assertEqual(report["source_rows_in_same_position"], 4)
        self.assertEqual(report["uci_and_openml_positional_test_multiset_intersection"], 889)
        self.assertEqual(report["uci_ordered_16000_4000"]["test_rows_seen"], 380)
        self.assertEqual(sum(fold["test_rows_seen"] for fold in report["folds"]), 2081)
