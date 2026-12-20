import unittest

from audit_openml_cnae import collision_summary


def split_for_half(n):
    return [(("TEST" if i // (n // 2) == fold else "TRAIN"), str(i), "0", str(fold))
            for fold in (0, 1) for i in range(n)]


class CNAEAuditTest(unittest.TestCase):
    def test_disjoint_ids_can_still_contain_identical_predictors(self):
        features = [b"a", b"b", b"c", b"d", b"a", b"e", b"f", b"g"]
        labels = ["1", "1", "2", "2", "2", "2", "1", "1"]
        r = collision_summary(features, labels, split_for_half(8), folds=2)
        self.assertEqual(r["unique_predictor_rows"], 7)
        self.assertEqual(r["repeated_predictor_signatures"], 1)
        self.assertEqual(r["rows_with_repeated_predictors"], 2)
        self.assertEqual(r["predictor_signatures_with_conflicting_labels"], 1)
        self.assertEqual([f["test_rows_with_identical_training_features"] for f in r["folds"]], [1, 1])

    def test_duplicate_predictors_within_one_side_are_not_cross_role_matches(self):
        features = [b"a", b"a", b"c", b"d", b"e", b"e", b"f", b"g"]
        labels = ["1", "1", "2", "2", "2", "2", "1", "1"]
        r = collision_summary(features, labels, split_for_half(8), folds=2)
        self.assertEqual(r["rows_with_repeated_predictors"], 4)
        self.assertEqual(r["predictor_signatures_with_conflicting_labels"], 0)
        self.assertEqual([f["test_rows_with_identical_training_features"] for f in r["folds"]], [0, 0])
