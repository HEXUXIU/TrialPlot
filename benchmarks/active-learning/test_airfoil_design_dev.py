from pathlib import Path
import tempfile
import unittest

import numpy as np
from sklearn.preprocessing import StandardScaler

from airfoil_design_dev import read_source
from regression_design_dev import design


class MixedDesignTest(unittest.TestCase):
    def test_mixed_rank_one_matches_explicit_updates(self):
        for seed in range(30):
            x=np.random.default_rng(seed+2701).normal(size=(31,5))
            order=np.random.default_rng(seed).permutation(len(x))
            z=np.column_stack((np.ones(len(x)),StandardScaler().fit_transform(x[order])))
            c=z.T@z/len(z)
            result,variance=design(x,18,seed,"mixed-D")
            np.testing.assert_array_equal(result[:8],design(x,8,seed,"mixed-D")[0])
            a=np.eye(z.shape[1])
            remaining=set(range(len(x)))
            for step,q in enumerate(result):
                i=int(np.flatnonzero(order==q)[0])
                self.assertIn(i,remaining)
                if step%2==0:
                    self.assertEqual(i,min(remaining))
                else:
                    def objective(j): return np.linalg.slogdet(a+np.outer(z[j],z[j]))[1]
                    self.assertAlmostEqual(objective(i),max(map(objective,remaining)),places=10)
                a+=np.outer(z[i],z[i])
                remaining.remove(i)
                self.assertAlmostEqual(variance[step+1],float(np.trace(c@np.linalg.inv(a))),places=10)
                self.assertLessEqual(variance[step+1],variance[step])

    def test_bad_source_is_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            path=Path(td)/"bad.zip"
            path.write_bytes(b"not the pinned data")
            with self.assertRaisesRegex(ValueError,"checksum"):
                read_source(path)
