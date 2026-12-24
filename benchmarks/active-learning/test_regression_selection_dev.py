import unittest
from unittest.mock import patch

import numpy as np
from regression_selection_dev import selection, MENU


class SelectionTest(unittest.TestCase):
    def setUp(self):
        self.x=np.arange(24.).reshape(12,2)
        self.y=np.arange(12.)
        self.groups=np.repeat(np.arange(4),3)

    def test_each_acquired_record_scored_once_with_pooled_mae(self):
        # The mock predictor makes the error for a row known regardless of fit.
        rows={m:[] for m in MENU}
        slope={"median":0., "ridge":1., "extra_trees":2.}
        def fake(m, x, y, v, seed):
            assert not np.intersect1d(x[:,0],v[:,0]).size
            rows[m].extend(v[:,0].tolist())
            return v[:,0]/2+slope[m]
        for mode in (False,True):
            rows={m:[] for m in MENU}
            with patch("regression_selection_dev.predict",side_effect=fake) as p:
                choice,mean,shared=selection(self.x,self.y,self.groups,19,grouped=mode)
            self.assertEqual(p.call_count,9)
            self.assertEqual(choice,0)
            np.testing.assert_array_equal(mean,[0.,1.,2.])
            for values in rows.values():
                self.assertEqual(sorted(values),self.x[:,0].tolist())
            if mode:
                self.assertEqual(shared,0)
            else:
                self.assertGreater(shared,0)

    def test_group_fit_and_validation_are_disjoint(self):
        def fake(m,x,y,v,seed):
            train_groups=(x[:,0]//6).astype(int)
            val_groups=(v[:,0]//6).astype(int)
            self.assertFalse(np.intersect1d(train_groups,val_groups).size)
            return y.mean()+np.zeros(len(v))
        with patch("regression_selection_dev.predict",side_effect=fake):
            choice,_,overlap=selection(self.x,self.y,self.groups,9,grouped=True)
        self.assertEqual(choice,0)  # explicit menu-order tie
        self.assertEqual(overlap,0)

    def test_insufficient_groups_and_nonfinite_predictions_refuse(self):
        with self.assertRaisesRegex(ValueError,"three distinct"):
            selection(self.x,self.y,np.zeros(12),9,grouped=True)
        with patch("regression_selection_dev.predict",side_effect=lambda m,x,y,v,s:np.full(len(v),np.nan)):
            with self.assertRaisesRegex(ValueError,"invalid"):
                selection(self.x,self.y,self.groups,9,grouped=True)


if __name__=="__main__":
    unittest.main()
