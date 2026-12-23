import unittest
import numpy as np
from bike_residual_dev import blend_weight,split,validation_fit


class ResidualTest(unittest.TestCase):
    def test_weight_matches_all_breakpoints_on_random_integer_samples(self):
        rng=np.random.default_rng(73)
        for _ in range(200):
            y,a,b=[rng.integers(-10,11,size=12).astype(float) for _ in range(3)]
            s=b-a; mask=s!=0
            knots=[0.,1.,*np.clip((y[mask]-a[mask])/s[mask],0.,1.)]
            err=lambda w:np.abs(y-(a+w*(b-a))).sum()
            self.assertAlmostEqual(err(blend_weight(y,a,b)),min(map(err,knots)),places=11)

    def test_constant_predictions_and_boundary(self):
        self.assertEqual(blend_weight([2,3],[1,1],[1,1]),0)
        self.assertEqual(blend_weight([10,10],[1,1],[2,2]),1)
        for y,a,b in (([],[],[]),([1],[2,3],[1]),([1],[np.nan],[2])):
            with self.assertRaises(ValueError):blend_weight(y,a,b)

    def test_chronological_windows(self):
        times=np.arange(np.datetime64("2011-01-01","h"),np.datetime64("2013-01-01","h"))
        f,v,t=split(times,"2012-05-01","2012-06-01")
        self.assertEqual([len(f),len(v),len(t)],[90*24,30*24,31*24])
        self.assertTrue(max(times[f])<min(times[v]) and max(times[v])<min(times[t]))

    def test_review_answers_cannot_change_validation_choices(self):
        from threadpoolctl import threadpool_limits
        rng=np.random.default_rng(17)
        x=rng.normal(size=(100,7))
        y=rng.normal(size=100)
        f,v=np.arange(60),np.arange(60,80)
        with threadpool_limits(limits=1):
            a=validation_fit(x,y,f,v)[1:]
            y[80:]+=10000
            b=validation_fit(x,y,f,v)[1:]
        self.assertEqual(a,b)
