import tempfile
import unittest
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from agentic_automl.forecast_check import _minute_label
from agentic_automl.numeric_run import fit_menu
from seoul_rolling_menu_dev import (LAGS, NAMES, arrays, cyclic, loss, read_rows,
                                   select, split, predict)


class SeoulRollingMenuTest(unittest.TestCase):
    def test_causal_lags_and_current_target_are_distinct(self):
        start = _minute_label("2018-01-01T00:00", "local-label")
        rows = {start+60*i:i for i in range(400)}
        t,x,y = arrays(rows)
        for i,k in enumerate(LAGS):
            np.testing.assert_array_equal(x[:,4+i],y-k)
        where = 200
        changed = rows.copy()
        changed[t[where]] += 99999
        t2,x2,y2 = arrays(changed)
        np.testing.assert_array_equal(t,t2)
        np.testing.assert_array_equal(x[:where+1], x2[:where+1])
        np.testing.assert_array_equal(cyclic(x)[:where+1],cyclic(x2)[:where+1])
        self.assertNotEqual(y[where],y2[where])
        self.assertNotEqual(x[where+1,4],x2[where+1,4])

    def test_disjoint_chronological_split_and_exclusive_end(self):
        start = _minute_label("2018-01-01T00:00", "local-label")
        t = start+60*np.arange(24*120)
        f,v,r = split(t,("2018-02-01","2018-03-01","2018-04-01"))
        self.assertEqual([len(f),len(v),len(r)],[31*24,28*24,31*24])
        self.assertLess(t[f[-1]],t[v[0]])
        self.assertLess(t[v[-1]],t[r[0]])
        self.assertEqual(t[r[-1]]+60,_minute_label("2018-04-01T00:00","local-label"))

    def test_base_reproduces_current_product_and_review_cannot_select(self):
        rng=np.random.default_rng(15)
        x=rng.uniform(0,200,(220,7))
        y=2*x[:,4]+rng.uniform(0,30,220)
        f=np.arange(140)
        v=np.arange(140,180)
        with threadpool_limits(limits=1):
            baseline,_,scores,_=fit_menu(x,y,f,v,17)
            models,a,b,e=select(x,y,f,v)
            modified=y.copy()
            modified[180:]+=1000000
            models2,a2,b2,e2=select(x,modified,f,v)
        for i,metrics in enumerate(scores):
            self.assertEqual(metrics["mae"],a[i]["validation"]["mae"])
        np.testing.assert_array_equal(baseline.predict(x[180:]),predict(b,models[b],x[180:]))
        self.assertEqual((b,e),(b2,e2))
        self.assertEqual([rec["validation"] for rec in a],[rec["validation"] for rec in a2])
        for i in range(len(NAMES)):
            np.testing.assert_array_equal(predict(i,models[i],x[180:]),
                                          predict(i,models2[i],x[180:]))

    def test_metrics_preserve_zero_and_empty_subgroup(self):
        z=loss(np.array([0.,2.]),np.array([1.,5.]))
        self.assertEqual((z["mae"],z["zero_count"],z["zero_mae"],z["nonzero_mae"]),(2.,1,1.,3.))
        self.assertIsNone(loss(np.array([2.]),np.array([1.]))["zero_mae"])
        with self.assertRaises(ValueError):
            loss(np.array([2.]),np.array([float("nan")]))

    def test_unpinned_input_is_refused(self):
        with tempfile.TemporaryDirectory() as td:
            path=Path(td)/"source.csv"
            path.write_text("time_label,rented_bike_count\n2018-01-01T00:00,10\n")
            with self.assertRaisesRegex(ValueError,"pinned"):
                read_rows(path)
