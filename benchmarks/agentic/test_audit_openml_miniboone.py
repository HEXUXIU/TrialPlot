import unittest

from audit_openml_miniboone import overlap, scan


def event(first):
    return [first] + ["0"] * 49


class MiniBooNEAuditTest(unittest.TestCase):
    def test_spelling_roundoff_and_source_order(self):
        x, y = event("-999"), event("0.468803")
        mirror = [["True", *x], ["False", *event("0.46880299999999997")]]
        labels, source, observed, stats = scan(iter([" ".join(x), " ".join(y)]), iter(mirror), (1, 1))
        self.assertEqual(labels, ["True", "False"])
        self.assertEqual(stats["rows_containing_exact_minus_999"], {"True": 1})
        self.assertEqual(stats["binary64_cells_different"], 1)
        self.assertEqual(source[0], observed[0])
        self.assertNotEqual(source[1], observed[1])

    def test_mirror_change_other_than_roundoff_fails(self):
        x = event("1")
        with self.assertRaisesRegex(ValueError, "serialization tolerance"):
            scan(iter([" ".join(x)]), iter([["True", *event("1.001")]]), (1, 0))
        with self.assertRaisesRegex(ValueError, "label order"):
            scan(iter([" ".join(x)]), iter([["False", *x]]), (1, 0))

    def test_twins_count_only_if_available_in_training(self):
        keys = [b"a", b"a", b"b", b"b", b"b", b"c"]
        folds = dict(enumerate([0, 0, 1, 1, 2, 2]))
        got = overlap(keys, [0, 0, 0, 1, 1, 0], folds)
        self.assertEqual(got["distinct_vectors"], 3)
        self.assertEqual(got["conflicting_label_groups"], 1)
        self.assertEqual(got["test_occurrences_with_identical_train_vector"], 3)
        self.assertEqual(got["by_fold"][:3], [0, 2, 1])


if __name__ == "__main__":
    unittest.main()
