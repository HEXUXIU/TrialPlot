from collections import Counter
import unittest

from exact_vector_learning_curves import first_per_vector, labeled_sets


class FixedBudgetDevelopmentControl(unittest.TestCase):
    def test_nested_equal_class_budgets(self):
        labels = ["a", "b", "c"] * 20
        pool = list(range(30))
        small, large = labeled_sets(pool, labels, 43, (11, 23))
        self.assertEqual(len(small), 11)
        self.assertEqual(len(large), 23)
        self.assertTrue(set(small) <= set(large) <= set(pool))
        self.assertEqual(Counter(labels[i] for i in small), {"a": 4, "b": 4, "c": 3})
        self.assertEqual(labeled_sets(pool, labels, 43, (11, 23)), [small, large])
        with self.assertRaisesRegex(ValueError, "class quotas"):
            labeled_sets(pool, labels, 43, (31,))

    def test_one_representative_per_numeric_vector(self):
        x = [(-0., 5.), (1., 2.), (0., 5.), (3., 5.), (1., 2.)]
        self.assertEqual(first_per_vector([0, 2, 4, 1, 3], x), [0, 4, 3])
