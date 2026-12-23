import unittest
import numpy as np
from facility_lazy import lazy_batch
from facility_continuation import marginal_batch


class LazyTest(unittest.TestCase):
    def test_exact_order_on_discrete_and_near_tied_distances(self):
        rng=np.random.default_rng(431)
        for i in range(240):
            n=int(rng.integers(8,90))
            x=rng.integers(-3,4,(n,3)).astype(float)
            if i%3:
                x+=rng.normal(0,1e-14 if i%3==1 else .1,x.shape)
            d=np.linalg.norm(x[:,None]-x[None,:],axis=2)
            remain=rng.permutation(n)[3:]
            b=min(len(remain),int(rng.integers(1,12)))
            a=marginal_batch(d,remain,b)
            p,rows=lazy_batch(d,remain,b)
            np.testing.assert_array_equal(a,p)
            self.assertLessEqual(rows,b*len(remain)-b*(b-1)//2)
    def test_all_tied_and_one_request(self):
        d=np.ones((150,150))-np.eye(150)
        remain=np.arange(1,150)[::-1]
        for b in (1,15,149):
            actual,rows=lazy_batch(d,remain,b)
            np.testing.assert_array_equal(actual,np.arange(1,b+1))
            self.assertEqual(rows,len(remain)+b-1)
    def test_invalid_batch(self):
        with self.assertRaises(ValueError):
            lazy_batch(np.eye(4),[0,1,2,3],2)


if __name__=="__main__":
    unittest.main()
