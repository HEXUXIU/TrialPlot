import unittest
import numpy as np
from sklearn.ensemble import ExtraTreesRegressor
from concrete_adaptive_interval import center_and_scale, calibrate, summarize


class AdaptiveIntervalTest(unittest.TestCase):
    def test_constant_scale_does_not_change_interval(self):
        residual=np.arange(1,11,dtype=float)
        groups=np.arange(10)
        a=np.ones_like(residual)
        b=2*a
        qa=calibrate(residual,a,groups,9,10)
        qb=calibrate(residual,b,groups,9,10)
        self.assertEqual(qa,2*qb)
        self.assertEqual(summarize(residual,a,groups,qa),summarize(residual,b,groups,qb))

    def test_group_max_normalizes_before_aggregation(self):
        residual=np.array([2.,8.,9.,3.])
        scale=np.array([1.,8.,3.,1.])
        groups=np.array([0,0,1,2])
        self.assertEqual(calibrate(residual,scale,groups,3,4),3.)
        self.assertEqual(summarize(residual,scale,groups,2.)[-2:],[2,1])

    def test_center_is_exact_and_constant_model_has_nonzero_scale(self):
        x=np.arange(20).reshape(-1,1)
        model=ExtraTreesRegressor(n_estimators=7,random_state=3,n_jobs=1)
        for y in (np.ones(len(x)),np.sin(x.ravel())):
            model.fit(x,y)
            center,scale=center_and_scale(model,x,.25)
            np.testing.assert_array_equal(center,model.predict(x))
            self.assertTrue((scale>=.25).all())
            if np.all(y==1):
                np.testing.assert_array_equal(scale,np.full(len(x),.25))

    def test_invalid_scale_and_infinite_interval(self):
        r=np.array([1.,2.])
        for scale in (np.array([1.,0.]), np.array([1.,np.nan]), np.array([1.])):
            with self.assertRaises(ValueError):
                calibrate(r,scale,np.array([0,1]),9,10)
        scale=np.ones_like(r)
        q=calibrate(r,scale,np.array([0,1]),9,10)
        self.assertIsNone(q)
        self.assertEqual(summarize(r,scale,np.array([0,1]),q),[None,None,None,None,2,2])
