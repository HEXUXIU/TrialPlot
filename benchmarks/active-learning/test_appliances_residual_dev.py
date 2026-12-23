import tempfile
import unittest
from datetime import datetime,timedelta
from pathlib import Path
import numpy as np

from appliances_residual_dev import features,split,read_source,WINDOWS


class AppliancesTest(unittest.TestCase):
    def test_windows_have_fixed_sizes_and_nonoverlapping_review(self):
        times=np.arange(np.datetime64("2016-01-18T17:00","m"),
                        np.datetime64("2016-05-27T18:10","m"),10)
        previous=set()
        for a,b in WINDOWS:
            f,v,t=split(times,a,b)
            self.assertEqual([len(f),len(v),len(t)],[6480,2016,2016])
            self.assertLess(max(f),min(v))
            self.assertLess(max(v),min(t))
            self.assertFalse(previous.intersection(t))
            previous.update(t)

    def test_lags_are_exact_minutes_not_row_offsets(self):
        start=datetime(2016,1,1)
        observations={start+timedelta(minutes=10*i):i for i in range(1012)}
        times,x,y=features(observations)
        np.testing.assert_array_equal(y,[1008,1009,1010,1011])
        np.testing.assert_array_equal(x[:,-3:],[[1007,864,0],[1008,865,1],[1009,866,2],[1010,867,3]])
        del observations[start+timedelta(minutes=10)]
        _,_,y=features(observations)
        np.testing.assert_array_equal(y,[1008,1010,1011])

    def test_changed_source_refused(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/"changed.csv"
            path.write_text("date,Appliances\n")
            with self.assertRaisesRegex(ValueError,"fingerprint"):
                read_source(path)
