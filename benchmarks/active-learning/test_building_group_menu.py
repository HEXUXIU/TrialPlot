import unittest
import numpy as np
from threadpoolctl import threadpool_limits
from building_group_menu import fixed_fold, choose


class GroupMenuTest(unittest.TestCase):
    def test_complete_nonoverlapping_review_shapes(self):
        groups=np.repeat([f"shape-{i:02}" for i in range(12)],64)
        reviews=[]
        for fold in range(12):
            t,v,r=fixed_fold(groups,fold)
            parts=[set(groups[p]) for p in (t,v,r)]
            self.assertEqual([len(p) for p in parts],[9,2,1])
            self.assertEqual(sum(map(len,parts)),len(set.union(*parts)))
            self.assertEqual(len(set.union(*map(set,(t,v,r)))),len(groups))
            reviews.extend(r.tolist())
        self.assertEqual(sorted(reviews),list(range(768)))

    def test_changing_review_answers_cannot_change_selection_or_prediction(self):
        rng=np.random.default_rng(19)
        x=rng.normal(size=(768,8));y=x[:,0]**2+x[:,2]
        groups=np.repeat([f"shape-{i:02}" for i in range(12)],64)
        train,val,review=fixed_fold(groups,0)
        acquired=train[:40]
        modified=y.copy();modified[review]+=1e9
        with threadpool_limits(limits=1):
            a=choose(x,y,acquired,val,review,17)
            b=choose(x,modified,acquired,val,review,17)
        for key in ("base_name","expanded_name","base_validation","extra_validation"):
            self.assertEqual(a[key],b[key])
        for key in ("base_prediction","expanded_prediction","guarded_prediction","median_prediction"):
            np.testing.assert_array_equal(a[key],b[key])

    def test_extrapolation_guard_is_exact_and_uses_only_acquired_bounds(self):
        rng=np.random.default_rng(23)
        x=rng.normal(size=(768,8));y=x[:,0]**2
        groups=np.repeat([f"shape-{i:02}" for i in range(12)],64)
        train,val,review=fixed_fold(groups,0)
        acquired=train[:40]
        x[review[:10],0]=100
        # Validation would hide the extrapolation if mistakenly included.
        x[val[:10],0]=101
        with threadpool_limits(limits=1):
            result=choose(x,y,acquired,val,review,17)
        outside=np.any((x[review]<x[acquired].min(axis=0))|
                       (x[review]>x[acquired].max(axis=0)),axis=1)
        self.assertTrue(outside[:10].all())
        self.assertEqual(result["guarded_outside_rows"],int(outside.sum()))
        np.testing.assert_array_equal(result["guarded_prediction"][outside],result["base_prediction"][outside])
        np.testing.assert_array_equal(result["guarded_prediction"][~outside],result["expanded_prediction"][~outside])

    def test_bad_groups_fail(self):
        with self.assertRaises(ValueError):
            fixed_fold(np.repeat(["a","b"],128),0)
