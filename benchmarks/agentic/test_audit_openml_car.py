import unittest

from audit_openml_car import arff_body, audit_folds


class CarAudit(unittest.TestCase):
    def test_rows_partition_exactly_once(self):
        labels = ("a", "b", "a", "b")
        rows = [(("TEST" if row // 2 == fold else "TRAIN"), str(row), "0", str(fold))
                for fold in range(2) for row in range(4)]
        self.assertEqual(audit_folds(rows, labels, 2),
                         [{"fold": i, "train": 2, "test": 2} for i in range(2)])
        for invalid, message in (
            (rows + [rows[0]], "duplicate"),
            (rows[1:], "incomplete"),
            (rows + [("TRAIN", "0", "0", "0")], "overlap"),
            (rows[:4] + [(*r[:3], "1") for r in rows[:4]], "exactly once"),
            (rows[:3] + [("X", "3", "0", "0")] + rows[4:], "invalid split"),
            ([("TEST" if row % 2 == fold else "TRAIN", str(row), "0", str(fold))
              for fold in range(2) for row in range(4)], "class missing"),
        ):
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                audit_folds(invalid, labels, 2)

    def test_parser_checks_data_marker_and_preserves_quoted_fields(self):
        self.assertEqual(arff_body(b'@data\n"a,b",x\n'), [["a,b", "x"]])
        with self.assertRaisesRegex(ValueError, "data section"):
            arff_body(b"@relation empty\n")
