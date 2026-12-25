import unittest
import numpy as np
from threadpoolctl import threadpool_limits
from building_group_menu import fixed_fold
from building_group_crossfit import choose_crossfit


class CrossfitTest(unittest.TestCase):
    def test_review_label_isolation_and_extra_fit_ledger(self):
        rng=np.random.default_rng(2)
        x=rng.normal(size=(768,8));y=x[:,0]**2+x[:,1]
        groups=np.repeat([f"shape-{i:02}" for i in range(12)],64)
        train,val,review=fixed_fold(groups,0)
        acquired=np.array(sorted(rng.choice(train,40,replace=False)))
        modified=y.copy();modified[review]+=1e9
        with threadpool_limits(limits=1):
            a=choose_crossfit(x,y,groups,acquired,val,review,17)
            b=choose_crossfit(x,modified,groups,acquired,val,review,17)
        self.assertEqual(a["scores"],b["scores"])
        self.assertEqual(a["choices"],b["choices"])
        self.assertEqual(a["fit_count"],5*(1+len(set(groups[acquired]))))
        for k in a["prediction"]:
            np.testing.assert_array_equal(a["prediction"][k],b["prediction"][k])

    def test_one_acquired_group_is_rejected(self):
        x=np.ones((20,2));y=np.ones(20);g=np.repeat(["a","b"],10)
        with self.assertRaises(ValueError):
            choose_crossfit(x,y,g,np.arange(5),np.arange(10,15),np.arange(15,20),17)
