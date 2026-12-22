import unittest

import numpy as np

from known_label_start_probe import label_allocations


class KnownAnswerControlTests(unittest.TestCase):
    def test_unseen_class_replaces_one_row_without_changing_budget(self):
        order = np.array([0, 1, 2, 3, 4])
        for labels in (np.array([0, 0, 0, 1, 0]), np.array([1, 1, 1, 0, 1])):
            random, oracle = label_allocations(order, labels, 3)
            self.assertEqual(random.tolist(), [0, 1, 2])
            self.assertEqual(oracle.tolist(), [0, 1, 3])
            self.assertEqual(set(labels[oracle]), {0, 1})

    def test_two_classes_means_no_replacement(self):
        order = np.array([0, 2, 1, 3])
        labels = np.array([0, 0, 1, 1])
        random, oracle = label_allocations(order, labels, 2)
        self.assertEqual(random.tolist(), [0, 2])
        self.assertEqual(oracle.tolist(), [0, 2])
