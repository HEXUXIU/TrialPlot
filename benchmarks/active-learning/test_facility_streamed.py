import unittest
import numpy as np
from facility_continuation import marginal_batch
from facility_lazy import lazy_batch
from facility_streamed import RowDistances


class StreamedTest(unittest.TestCase):
    def test_same_rows_and_picks_as_canonical_dense(self):
        rng=np.random.default_rng(126)
        for i in range(100):
            x=rng.integers(-3,4,(25,5)).astype(float)
            if i%2:
                x+=rng.normal(0,1e-13,x.shape)
            d=RowDistances(x)
            dense=d[np.arange(len(x))]
            remain=rng.permutation(len(x))[3:]
            np.testing.assert_array_equal(d[remain],dense[remain])
            picked,scans=lazy_batch(d,remain,8)
            expected,base=lazy_batch(dense,remain,8)
            np.testing.assert_array_equal(picked,expected)
            np.testing.assert_array_equal(picked,marginal_batch(dense,remain,8))
            self.assertEqual(base,scans)

    def test_near_equal_large_coordinate_distances(self):
        x=np.array([[1e12,0],[1e12+1e-3,0],[1e12,1e-3]])
        d=RowDistances(x)
        self.assertGreater(d[0][1],0)
        self.assertGreater(d[0][2],0)
        self.assertEqual(d[0][0],0)
        np.testing.assert_array_equal(d[[1,0]][0],d[1])


if __name__=="__main__":
    unittest.main()
