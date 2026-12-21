import unittest

from audit_openml_shuttle import count_original_overlap, summarize_folds


class ShuttleAuditTests(unittest.TestCase):
    def test_counts_omitting_time_do_not_count_same_time_alone(self):
        rows = [(11, 2, 1), (12, 2, 1), (11, 3, 2), (11, 2, 2)]
        self.assertEqual(count_original_overlap(rows[:1], rows[1:]), {
            "test_same_time_value_in_train": 2,
            "test_same_predictors_in_train": 1,
            "test_same_predictors_without_time_in_train": 2,
        })

    def test_each_record_is_tested_once_and_matches_omit_time(self):
        full = [(i, 1) for i in range(10)]
        rows = [("TEST" if i == k else "TRAIN", str(i), "0", str(k))
                for k in range(10) for i in range(10)]
        result = summarize_folds(rows, full, [r[1:] for r in full])
        self.assertEqual(len(result), 10)
        self.assertTrue(all(x["test_same_predictors_in_train"] == 0 and
                            x["test_same_time_value_in_train"] == 0 and
                            x["test_same_predictors_without_time_in_train"] == 1 for x in result))
        with self.assertRaisesRegex(ValueError, "duplicate"):
            summarize_folds(rows + rows[:1], full, [r[1:] for r in full])
        with self.assertRaisesRegex(ValueError, "inconsistent"):
            summarize_folds(rows[:-1], full, [r[1:] for r in full])
