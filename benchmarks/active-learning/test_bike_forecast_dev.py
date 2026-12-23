import unittest
from datetime import datetime,timedelta

import numpy as np
from bike_forecast_dev import features,split_window


class BikeForecastTest(unittest.TestCase):
    def test_exact_lags_not_row_offsets(self):
        start=datetime(2012,1,1)
        obs={start+timedelta(hours=i):(i,0) for i in range(200)}
        del obs[start+timedelta(hours=175)]
        ts,c,x,y=features(obs)
        by={int(v):r for v,r in zip(y,x)}
        self.assertNotIn(175,by)
        self.assertNotIn(176,by)  # missing previous hour
        self.assertNotIn(199,by)  # missing same hour previous day
        self.assertEqual(by[178][-3:].tolist(),[177,154,10])
        self.assertEqual(len(c),len(y))

    def test_future_answers_never_affect_earlier_features(self):
        start=datetime(2012,1,1)
        obs={start+timedelta(hours=i):(i,0) for i in range(220)}
        a=features(obs)
        obs[start+timedelta(hours=210)]=(12345,0)
        b=features(obs)
        np.testing.assert_array_equal(a[2][a[3]<=210],b[2][a[3]<=210])
        self.assertNotEqual(a[2][43,-3],b[2][43,-3]) # time index 211

    def test_matched_windows_future_lag_embargo(self):
        ts=np.arange(np.datetime64("2012-01-01","h"),np.datetime64("2013-01-01","h"))
        a,b,c=split_window(ts,"2012-05-01","2012-06-01",1201)
        self.assertEqual(len(a),len(c))
        self.assertTrue(max(ts[a])<min(ts[b]))
        self.assertFalse(set(a)&set(b) or set(c)&set(b))
        future=ts[c][ts[c]>=np.datetime64("2012-06-01","h")]
        self.assertEqual(len(future),len(a)//2)
        self.assertTrue(min(future)>=np.datetime64("2012-06-08","h"))
