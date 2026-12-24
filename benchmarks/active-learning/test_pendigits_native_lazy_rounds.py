import unittest

import numpy as np
from threadpoolctl import threadpool_limits

from pendigits_native_lazy_rounds import trajectory, BUDGET


class RoundProbeTest(unittest.TestCase):
    def test_review_labels_do_not_change_acquisitions(self):
        rng=np.random.default_rng(712)
        y=np.arange(260)%3
        x=rng.normal(size=(260,4))+y[:,None]
        start,options,review=np.arange(40),np.arange(40,230),np.arange(230,260)
        changed=y.copy()
        changed[review]=(y[review]+1)%3
        with threadpool_limits(limits=1):
            a,_=trajectory(x,y,start,options,review,2501,80,"eager",None)
            b,_=trajectory(x,changed,start,options,review,2501,80,"eager",None)
        self.assertEqual(a["training_labels"],BUDGET)
        self.assertEqual(a["validation_labels_used"],0)
        self.assertEqual(a["fits"],3)
        self.assertEqual(a["acquired_sha256"],b["acquired_sha256"])
        self.assertEqual(a["prediction_sha256"],b["prediction_sha256"])
        self.assertEqual(a["rng_tail_sha256"],b["rng_tail_sha256"])

    def test_overlap_refused(self):
        with self.assertRaises(ValueError):
            trajectory(np.zeros((3,2)),np.zeros(3),np.array([0]),np.array([1,2]),
                       np.array([2]),5,20,"eager",None)
