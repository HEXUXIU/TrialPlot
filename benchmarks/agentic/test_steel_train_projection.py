import csv
import io
import unittest

from steel_train_projection import project


class SteelProjectionTest(unittest.TestCase):
    def fixture(self):
        data = [[str(i)] * 27 + ["outcome-not-for-export"] * 6 + [str(i % 2 + 1)]
                for i in range(20)]
        roles = [["TEST" if i // 2 == f else "TRAIN", str(i), "0", str(f)]
                 for f in range(10) for i in range(20)]
        return data, roles

    def test_only_measurements_and_training_labels(self):
        data, roles = self.fixture()
        out, meta = project(data, roles, 0)
        rows = list(csv.reader(io.StringIO(out.decode())))
        self.assertEqual(meta["official_train_rows"], 18)
        self.assertEqual(meta["training_class_counts"], {"1": 9, "2": 9})
        self.assertEqual(rows[0], [f"V{i}" for i in range(1, 28)] + ["target"])
        self.assertEqual(rows[1:], [r[:27] + [r[-1]] for r in data[2:]])
        self.assertNotIn(b"outcome-not-for-export", out)

    def test_failed_membership_has_no_export(self):
        data, roles = self.fixture()
        with self.assertRaisesRegex(ValueError, "incomplete fold"):
            project(data, roles[:-1], 0)
        with self.assertRaisesRegex(ValueError, "fold"):
            project(data, roles, -1)


if __name__ == "__main__":
    unittest.main()
