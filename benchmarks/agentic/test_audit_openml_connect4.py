import unittest

from audit_openml_connect4 import geometry, mirror


class MirrorTest(unittest.TestCase):
    def test_columns_reverse_but_bottom_to_top_order_does_not(self):
        board = "012210" + "0" * 30 + "222100"
        reflected = "222100" + "0" * 30 + "012210"
        self.assertEqual(mirror(board), reflected)
        self.assertEqual(mirror(reflected), board)

    def test_mirror_pair_is_counted_once_and_self_mirror_is_not_a_twin(self):
        a = "120000" + "0" * 36
        b = mirror(a)
        symmetric = "0" * 18 + "222000" + "0" * 18
        self.assertEqual(geometry([a, a, b, symmetric]), {
            "unique_boards": 3, "self_symmetric_boards": 1, "distinct_mirror_pairs": 1,
        })
