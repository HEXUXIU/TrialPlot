import unittest
import numpy as np
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from mixed_sequential import next_batch


class MixedTest(unittest.TestCase):
    def test_allocation_and_no_peek_fallback(self):
        x=np.arange(60.0).reshape(-1,1)
        scaled=StandardScaler().fit_transform(x)
        remain=np.arange(10,60)
        order=np.arange(59,-1,-1)
        with threadpool_limits(limits=1):
            for policy in ("coverage","half_coverage"):
                plan=next_batch(x,scaled,order,501,policy)
                picked=plan(None,remain,10)
                self.assertEqual(len(set(picked)),10)
                self.assertTrue(set(picked)<=set(remain))
                np.testing.assert_array_equal(picked,plan(None,remain,10))
                if policy=="half_coverage":
                    self.assertEqual(picked[5:].tolist(),
                                     [i for i in order if i in remain and i not in picked[:5]][:5])


if __name__=="__main__":
    unittest.main()
