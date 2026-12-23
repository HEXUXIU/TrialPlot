import unittest

import numpy as np

from facility_grouped_refresh import grouped_batch
from facility_lazy import lazy_batch


class GroupedRefreshTest(unittest.TestCase):
    def test_exact_ties_rectangular_and_general(self):
        rng = np.random.default_rng(776)
        for n,m in ((6,1),(11,4),(32,32),(129,52)):
            for _ in range(8):
                for d in (rng.integers(0,5,(n,m)).astype(float),rng.random((n,m)),
                          np.zeros((n,m))):
                    remain=np.arange(2,n)
                    before=d.copy()
                    expected,scans=lazy_batch(d,remain,4)
                    for width in (1,8,32,64):
                        actual,count=grouped_batch(d,remain,4,width)
                        np.testing.assert_array_equal(actual,expected)
                        np.testing.assert_array_equal(d,before)
                        if width==1:
                            self.assertEqual(count,scans)

    def test_bad_refresh_width_refused(self):
        for width in (0,65):
            with self.assertRaises(ValueError):
                grouped_batch(np.zeros((4,4)),[1,2,3],2,width)
