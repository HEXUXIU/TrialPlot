import unittest

from audit_openml_aps import matches, scan


class APSMissingValues(unittest.TestCase):
    def test_missing_is_never_equal_to_zero_and_decimal_spellings_are_exact(self):
        self.assertTrue(matches("na", "?"))
        self.assertTrue(matches("2130706438", "2130706438.0"))
        self.assertTrue(matches("1000000000", "1e9"))
        self.assertFalse(matches("na", "0"))
        self.assertFalse(matches("0", "?"))
        self.assertFalse(matches("9007199254740992", "9007199254740993"))

    def test_complete_counts_use_same_rows_and_answer_groups(self):
        rows = [["pos", "2", "na"], ["neg", "0", "0"], ["neg", "na", "na"]]
        mirror = iter([["pos", "2.0", "?"], ["neg", "0", "0.0"], ["neg", "?", "?"]])
        labels, stats = scan(rows, mirror, 2)
        self.assertEqual(labels, ["pos", "neg", "neg"])
        self.assertEqual(stats["complete_rows_by_class"], {"neg": 1, "pos": 0})
        self.assertEqual(stats["missing_cells"], 3)
        self.assertEqual(stats["columns_with_missing_values"], 2)
        self.assertEqual(stats["maximum_missing_cells_in_one_column"], 2)

    def test_silent_imputation_refuses_alignment(self):
        with self.assertRaisesRegex(ValueError, "measurement"):
            scan([["neg", "na"]], iter([["neg", "0"]]), 1)
