import unittest
from unittest.mock import patch

import numpy as np
from threadpoolctl import threadpool_limits

from regression_policy_selection_dev import policy_choice,final_candidates
from regression_sequential_dev import models,POLICIES


class PolicySelectionTest(unittest.TestCase):
    def setUp(self):
        r=np.random.default_rng(77)
        self.x=r.normal(size=(80,3))
        self.y=r.normal(size=80)
        self.group=np.repeat(np.arange(8),3)
        self.acquired=np.arange(24)

    def test_choice_is_deterministic_minimum_from_group_disjoint_validation(self):
        x,y=self.x[:24],self.y[:24]
        # Distinct x rows allow independent check against fitted points.
        calls=[]
        original=models
        def spy(a,b,seed):
            indices=[int(np.flatnonzero(np.all(x==row,axis=1))[0]) for row in a]
            calls.append(indices)
            np.testing.assert_array_equal(b,y[indices])
            return original(a,b,seed)
        with threadpool_limits(limits=1),patch("regression_policy_selection_dev.models",side_effect=spy):
            a,e,counts=policy_choice(x,y,self.group,43)
        np.testing.assert_array_equal(a,np.argmin(e,axis=0))
        self.assertEqual(e.shape,(4,2))
        self.assertEqual(sum(c[1] for c in counts),24)
        self.assertEqual(len(calls),15)
        from sklearn.model_selection import GroupKFold
        for i,(pool,val) in enumerate(GroupKFold(3).split(x,groups=self.group)):
            self.assertFalse(np.intersect1d(self.group[pool],self.group[val]).size)
            for indices in calls[i*5:(i+1)*5]:
                self.assertLessEqual(set(indices),set(pool))
        with threadpool_limits(limits=1):
            b,f,other=policy_choice(x,y,self.group,43)
        np.testing.assert_array_equal(a,b)
        np.testing.assert_array_equal(e,f)
        self.assertEqual(counts,other)

    def test_final_candidates_reveal_only_first_24(self):
        class Guard:
            def __init__(self,y):self.y=y;self.calls=[]
            def __getitem__(self,index):
                self.calls.append(index.copy())
                return self.y[index]
        guard=Guard(self.y)
        with threadpool_limits(limits=1):
            q=final_candidates(self.x,guard,self.acquired,43)
        self.assertEqual(len(q),len(POLICIES))
        self.assertEqual(len(guard.calls),1)
        np.testing.assert_array_equal(guard.calls[0],self.acquired)
        unseen=self.y.copy();unseen[24:]+=100000
        with threadpool_limits(limits=1):
            other=final_candidates(self.x,unseen,self.acquired,43)
        for a,b in zip(q,other):
            np.testing.assert_array_equal(a,b)
            np.testing.assert_array_equal(a[:24],self.acquired)
            self.assertEqual(len(np.unique(a)),48)

    def test_insufficient_groups_or_answers_refuse(self):
        for x,y,g in ((self.x[:12],self.y[:12],self.group[:12]),
                      (self.x[:24],self.y[:24],np.zeros(24))):
            with self.assertRaises(ValueError):
                policy_choice(x,y,g,43)
