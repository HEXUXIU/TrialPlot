import unittest

from connect4_acquisition import select_folds


class OfficialSplit(unittest.TestCase):
    def test_folds_reconstruct_order_and_exclude_other_repeat(self):
        rows = [("TRAIN", "1", "0", "0"), ("TEST", "0", "0", "0"),
                ("TRAIN", "0", "0", "1"), ("TEST", "1", "0", "1"),
                ("TEST", "1", "1", "0")]
        self.assertEqual(list(select_folds(rows, 2, (0, 1))),
                         [(0, [1], [0]), (1, [0], [1])])

    def test_invalid_coverage_never_falls_back(self):
        examples = [
            [("TEST", "0", "0", "0")],
            [("TRAIN", "0", "0", "0"), ("TEST", "0", "0", "0")],
            [("TRAIN", "1", "0", "0"), ("TEST", "0", "0", "0"), ("TEST", "0", "0", "0")],
        ]
        for rows in examples:
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                list(select_folds(rows, 2, (0,)))
