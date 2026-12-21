from collections import Counter
import random
import unittest
from unittest.mock import patch

from exact_vector_dev_folds import partition, run


class ExactVectorFolds(unittest.TestCase):
    def test_groups_never_split_and_cover_all_rows(self):
        rng = random.Random(45)
        for _ in range(100):
            pairs = [((y, x), y) for y in range(3) for x in range(8)
                     for _ in range(rng.randrange(1, 10))]
            rng.shuffle(pairs)
            vectors, labels = zip(*pairs)
            folds = partition(vectors, labels, 3)
            self.assertEqual(folds, partition(vectors, labels, 3))
            self.assertEqual(sorted(sum(folds, [])), list(range(len(pairs))))
            seen = set()
            for fold in folds:
                keys = {vectors[i] for i in fold}
                self.assertFalse(keys & seen)
                seen |= keys
                self.assertEqual(set(Counter(labels[i] for i in fold)), {0, 1, 2})

    def test_conflicting_answers_refused_even_for_signed_zero(self):
        with self.assertRaisesRegex(ValueError, "conflicting"):
            partition([(0.,), (-0.,)], ["a", "b"], 2)

    def test_duplicate_rows_do_not_buy_more_independent_folds(self):
        with self.assertRaisesRegex(ValueError, "distinct vector"):
            partition([(0,), (0,), (0,), (1,), (2,)], ["a", "a", "a", "b", "b"], 2)

    def test_nonfinite_refused(self):
        with self.assertRaisesRegex(ValueError, "finite"):
            partition([(float("nan"),)], ["a"], 2)

    def test_magic_id_does_not_hide_duplicate_vectors(self):
        rows = [[str(i), *([str(v)] * 10), y] for i, (v, y) in enumerate(
            [(1, "a"), (1, "b"), (2, "a"), (3, "a"), (4, "b"), (5, "b")])]
        with patch("exact_vector_dev_folds.pinned"), patch(
            "exact_vector_dev_folds.arff_body", return_value=rows
        ), self.assertRaisesRegex(ValueError, "conflicting"):
            run("magic", None)
