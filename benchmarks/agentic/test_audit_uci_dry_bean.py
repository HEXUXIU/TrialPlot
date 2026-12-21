import unittest

from audit_uci_dry_bean import FEATURES, audit


class DryBeanAuditTests(unittest.TestCase):
    @staticmethod
    def row(value, label):
        return [value] + ["0"] * (FEATURES - 1) + [label]

    def test_qc_separates_equal_decimal_vectors_from_fp64_aliases(self):
        rows = [self.row("1", "a"), self.row("1.0", "a"),
                self.row("1.00000000000000001", "b"), self.row("-0", "a"),
                self.row("0", "c")]
        a = audit(rows)
        self.assertEqual(a["source_order_class_runs"], ["a", "b", "a", "c"])
        self.assertEqual(a["exact_decimal"]["unique_vectors"], 3)
        self.assertEqual(a["exact_decimal"]["conflicting_groups"], 1)
        self.assertEqual(a["binary64"]["unique_vectors"], 2)
        self.assertEqual(a["binary64"]["conflicting_groups"], 2)

    def test_rejects_nonfinite_and_invalid_width(self):
        for row in (self.row("NaN", "a"), self.row("1e500", "a"), ["0", "b"]):
            with self.subTest(row=row), self.assertRaises(ValueError):
                audit([row])
