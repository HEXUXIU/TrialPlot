import unittest
import numpy as np
from gradient_logdet_dev import gradient_parts,gram_column,gradient_select


class GradientLogDetTest(unittest.TestCase):
    def test_implicit_gram_matches_explicit_embedding(self):
        rng=np.random.default_rng(7)
        z=rng.normal(size=(15,6))
        p=rng.random((15,4));p/=p.sum(axis=1,keepdims=True)
        a,r=gradient_parts(z,p)
        g=np.einsum("ij,ik->ijk",a,r).reshape(15,-1)
        for j in range(len(z)):
            np.testing.assert_allclose(gram_column(a,r,j),g@g[j],rtol=1e-13,atol=1e-14)

    def test_greedy_logdet_matches_brute_for_many_inputs(self):
        rng=np.random.default_rng(8)
        for n,d,k in ((12,4,3),(20,7,5),(5,1,5)):
            for _ in range(20):
                z=rng.normal(size=(n,d))
                p=rng.random((n,3));p/=p.sum(axis=1,keepdims=True)
                a,r=gradient_parts(z,p)
                g=np.einsum("ij,ik->ijk",a,r).reshape(n,-1)
                want=[]
                for j in range(k):
                    def value(i):
                        rows=g[want+[i]]
                        return np.linalg.slogdet(np.eye(len(rows))+rows@rows.T)[1]
                    want.append(max((i for i in range(n) if i not in want),key=value))
                self.assertEqual(gradient_select(a,r,k,"logdet").tolist(),want)

    def test_badge_probability_selection_excludes_prior_rows(self):
        z=np.ones((7,2));r=np.zeros((7,2))
        a=gradient_select(z,r,7,"badge",np.random.default_rng(5))
        b=gradient_select(z,r,7,"badge",np.random.default_rng(5))
        self.assertEqual(a.tolist(),b.tolist())
        self.assertEqual(set(a),set(range(7)))

    def test_deterministic_zero_and_invalid(self):
        z=np.ones((7,2));r=np.zeros((7,2))
        for mode in ("logdet","spread"):
            self.assertEqual(gradient_select(z,r,5,mode).tolist(),list(range(5)))
        with self.assertRaises(ValueError):
            gradient_select(z,r,8,"logdet")
