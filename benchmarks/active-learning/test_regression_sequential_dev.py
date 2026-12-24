import unittest

import numpy as np
from threadpoolctl import threadpool_limits

from regression_sequential_dev import BUDGETS,POLICIES,next_batch,trajectory


class SequentialAcquisitionTest(unittest.TestCase):
    def setUp(self):
        self.rng=np.random.default_rng(97)
        self.x=self.rng.normal(size=(60,4))
        self.y=self.rng.normal(size=60)
        self.initial=np.arange(12)
        self.order=self.rng.permutation(len(self.x))
        self.disagreement=self.rng.random(len(self.x))

    def choose(self,d,policy,count=12):
        return next_batch(self.x,self.initial,d,self.order,count,policy)

    def test_all_valid_distinct_and_constant_rank_equivalent(self):
        for policy in POLICIES:
            a=self.choose(self.disagreement,policy)
            self.assertEqual(len(a),12)
            self.assertEqual(len(np.unique(a)),12)
            self.assertFalse(np.intersect1d(a,self.initial).size)
            np.testing.assert_array_equal(a,self.choose(self.disagreement,policy))
        np.testing.assert_array_equal(self.choose(np.zeros(60),"rank_distance"),
                                      self.choose(self.disagreement,"maximin"))
        np.testing.assert_array_equal(self.choose(self.disagreement,"rank_distance"),
                                      self.choose(self.disagreement*4+3,"rank_distance"))

    def test_maximin_matches_direct_greedy_with_seeded_tie_rule(self):
        selected=self.initial.tolist()
        for i in self.choose(self.disagreement,"maximin",count=24):
            remain=[j for j in self.order if j not in selected]
            score=[min(np.sum((self.x[j]-self.x[k])**2) for k in selected) for j in remain]
            self.assertEqual(i,remain[int(np.argmax(score))])
            selected.append(i)

    def test_all_remaining_and_tied_disagreement(self):
        remaining=self.order[~np.isin(self.order,self.initial)]
        for policy in POLICIES:
            np.testing.assert_array_equal(np.sort(self.choose(np.zeros(60),policy,len(remaining))),
                                          np.sort(remaining))
        np.testing.assert_array_equal(self.choose(np.zeros(60),"disagreement"),remaining[:12])

    def test_no_unacquired_label_access_and_nested_budgets(self):
        class Guard:
            def __init__(self,values):self.values=values;self.calls=[]
            def __getitem__(self,key):
                self.calls.append(key.copy())
                return self.values[key]
        for policy in POLICIES:
            guard=Guard(self.y)
            with threadpool_limits(limits=1):
                a=trajectory(self.x,guard,self.initial,43,policy)
            self.assertEqual(len(guard.calls),3)
            for i,((q,_),budget) in enumerate(zip(a,BUDGETS)):
                np.testing.assert_array_equal(q,guard.calls[i])
                self.assertEqual(len(q),budget)
                if i:
                    np.testing.assert_array_equal(q[:BUDGETS[i-1]],a[i-1][0])
            modified=self.y.copy()
            modified[~np.isin(np.arange(len(modified)),a[-1][0])]+=100000
            with threadpool_limits(limits=1):
                b=trajectory(self.x,modified,self.initial,43,policy)
            for (q,m),(r,n) in zip(a,b):
                np.testing.assert_array_equal(q,r)
                for f,g in zip(m,n):
                    np.testing.assert_array_equal(f.predict(self.x),g.predict(self.x))

    def test_invalid_selection_inputs(self):
        for d in (np.ones(59),np.full(60,-1.),np.full(60,np.nan)):
            with self.assertRaises(ValueError):
                self.choose(d,"rank_distance")
        with self.assertRaises(ValueError):
            self.choose(self.disagreement,"maximin",49)
        with self.assertRaises(ValueError):
            next_batch(self.x,[0,0],self.disagreement,self.order,12,"uniform")
