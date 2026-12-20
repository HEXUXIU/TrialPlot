import unittest

from audit_openml_segment import shared_source_bound, verify_mirror


class TestSegment(unittest.TestCase):
    def test_overlap_bound_with_unequal_folds(self):
        self.assertEqual(shared_source_bound([4, 2, 9, 3], 2), 5)
        self.assertEqual(shared_source_bound([231] * 10, 7), 693)
        self.assertEqual(shared_source_bound([4, 2], 7), 0)

    def test_lineage_checks_precision_label_order_and_width(self):
        a = ["0.123457"] * 19 + ["brickface"]
        b = ["0.654321"] * 19 + ["sky"]
        originals = [["0.12345678"] * 19 + ["1"], ["0.65432111"] * 19 + ["2"]]
        verify_mirror([a, b], originals)
        for changed in ([b, a], [a[:-1] + ["sky"], b], [a[:-2] + ["brickface"], b],
                        [["0.123456"] + a[1:], b], [a]):
            with self.subTest(changed=changed), self.assertRaises(ValueError):
                verify_mirror(changed, originals)
