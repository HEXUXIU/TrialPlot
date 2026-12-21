import unittest

from audit_openml_steel import reconcile


class SteelAuditTest(unittest.TestCase):
    def test_reconcile_two_binary_outcomes_exact_decimal_measurements(self):
        inputs = ["1.25"] * 27
        first = list("1000000")
        other = list("0000001")
        y, counts, unique = reconcile([inputs + first, inputs + other], [
            ["1.250"] * 27 + first[:-1] + ["1"],
            ["1.250"] * 27 + other[:-1] + ["2"],
        ])
        self.assertEqual(y, ["1", "2"])
        self.assertEqual(counts, {"Pastry": 1, "Other_Faults": 1})
        self.assertEqual(unique, 1)

    def test_changed_label_or_measurement_fails(self):
        inputs = ["1.25"] * 27
        bits = list("0000001")
        with self.assertRaisesRegex(ValueError, "one-hot"):
            reconcile([inputs + bits], [inputs + bits[:-1] + ["1"]])
        with self.assertRaisesRegex(ValueError, "measurements"):
            reconcile([inputs + bits], [["1.251"] * 27 + bits[:-1] + ["2"]])


if __name__ == "__main__":
    unittest.main()
