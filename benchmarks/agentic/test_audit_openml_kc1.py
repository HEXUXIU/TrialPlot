from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from audit_openml_cnae import collision_summary
from audit_openml_kc1 import parse_rows, run


def record(first="0", label="false"):
    return ",".join([first, *(["0"] * 20), label])


def table(*rows):
    return ("@relation sample\n@data\n" + "\n".join(rows)).encode()


class KC1AuditTest(unittest.TestCase):
    def test_numeric_spelling_and_label_conflicts_do_not_hide_a_cross_fold_match(self):
        x, y = parse_rows(table(record("0.00"), record("2", "true"),
                                record("-0.0", "true"), record("3")))
        roles = [("TEST" if i // 2 == f else "TRAIN", str(i), "0", str(f))
                 for f in range(2) for i in range(4)]
        result = collision_summary(x, y, roles, folds=2)
        self.assertEqual(result["unique_predictor_rows"], 3)
        self.assertEqual(result["predictor_signatures_with_conflicting_labels"], 1)
        self.assertEqual([v["test_rows_with_identical_training_features"]
                          for v in result["folds"]], [1, 1])

    def test_schema_or_nonfinite_values_stop_the_audit(self):
        for row in ["0,false", record("1", "other"), record("?"), record("NaN"), record("Infinity")]:
            with self.subTest(row=row), self.assertRaises(ValueError):
                parse_rows(table(row))

    def test_unpinned_bytes_fail_before_parsing(self):
        with TemporaryDirectory() as tmp:
            p = Path(tmp) / "data"
            p.write_bytes(b"x" * 167423)
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                run(p, Path(tmp) / "unused")
