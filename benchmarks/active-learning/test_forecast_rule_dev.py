import unittest
import numpy as np
from threadpoolctl import threadpool_limits
from forecast_rule_dev import rule_predictions,choose,fit_and_choose


class ForecastRuleTest(unittest.TestCase):
    def test_rule_is_exact_and_ignores_calendar(self):
        rng=np.random.default_rng(17)
        x=rng.integers(-1000,1001,size=(400,7)).astype(float)
        rules=rule_predictions(x)
        for i in range(3):
            np.testing.assert_array_equal(rules[i],x[:,4+i])
        np.testing.assert_array_equal(rules[3],[sorted(row[4:])[1] for row in x])
        x[:,:4]+=10000
        for before,after in zip(rules,rule_predictions(x)):
            np.testing.assert_array_equal(before,after)

    def test_ties_prefer_first_and_unrounded_error(self):
        y=np.array([1.,2.])
        self.assertEqual(choose(y,(y,y)),0)
        self.assertEqual(choose(y,(y+1e-8,y)),1)

    def test_review_targets_cannot_choose_recipe_or_weight(self):
        rng=np.random.default_rng(1)
        x=rng.normal(size=(100,7))
        y=rng.normal(size=100)
        f,v=np.arange(60),np.arange(60,80)
        with threadpool_limits(limits=1):
            before=fit_and_choose(x,y,f,v)
            y[80:]+=10000
            after=fit_and_choose(x,y,f,v)
        self.assertEqual(before[1:],after[1:])
        np.testing.assert_array_equal(before[0].predict(x[80:]),after[0].predict(x[80:]))
