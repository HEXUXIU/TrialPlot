from collections import Counter
import unittest

from audit_uci_raisin import describe, stratified_folds


class TestRaisin(unittest.TestCase):
    def test_proposed_splits_cover_once_and_hold_both_labels(self):
        labels = ["a"] * 30 + ["b"] * 20
        folds = stratified_folds(labels, 10)
        self.assertEqual(sorted(i for fold in folds for i in fold), list(range(50)))
        for fold in folds:
            self.assertEqual(Counter(labels[i] for i in fold), {"a": 3, "b": 2})
        self.assertEqual(stratified_folds(labels, 10), folds)

    def test_reject_insufficient_per_class_support(self):
        with self.assertRaisesRegex(ValueError, "each label"):
            stratified_folds(["a", "b", "a"], 2)

    def test_duplicates_count_by_numeric_value_not_spelling(self):
        with self.assertRaisesRegex(ValueError, "duplicate"):
            describe([["1"] * 7 + ["a"], ["1.00"] * 7 + ["b"]])
