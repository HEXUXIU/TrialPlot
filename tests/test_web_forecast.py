import unittest
from unittest.mock import patch

from agentic_automl.forecast_check import _minute_label
from agentic_automl import web_forecast


class RollingForecastWebTest(unittest.TestCase):
    def config(self,lags):
        last=_minute_label("2024-01-03T00:00Z","utc")
        return dict(time_column="time",target_column="value",time_basis="utc",step_minutes=60,
                    lag_steps=lags,grid_origin_minute=last-48*60,last_audited_minute=last)

    def test_calendar_only_still_requires_actual_predecessor_for_later_step(self):
        c=self.config([])
        known={c["last_audited_minute"]:12.0}
        first,t=web_forecast._preview(c,known,None,"m","s","p")
        self.assertEqual(first["at"],"2024-01-03T01:00Z")
        self.assertEqual(first["history"],[{"time":"2024-01-03T00:00Z","required_by_model":False,"available_in_audited_table":True}])
        self.assertEqual(web_forecast._observations(first,[],"utc"),{})
        later,_=web_forecast._preview(c,known,"2024-01-03T03:00Z","m","s","p")
        self.assertEqual(later["history"],[{"time":"2024-01-03T02:00Z","required_by_model":False,"available_in_audited_table":False}])
        with self.assertRaises(ValueError):web_forecast._observations(later,[],"utc")
        self.assertEqual(web_forecast._observations(later,[{"time":"2024-01-03T02:00Z","value":"8.5"}],"utc"),
                         {_minute_label("2024-01-03T02:00Z","utc"):8.5})
        self.assertNotEqual(first["preview_sha256"],later["preview_sha256"])

    def test_exact_lag_dates_no_past_offgrid_future_or_extra_values(self):
        c=self.config([1,24])
        last=c["last_audited_minute"]
        known={last:10,last-23*60:20}
        for at in ("2024-01-03T00:00Z","2024-01-03T00:30Z","2024-01-03T01:00","2024-01-99T00:00Z",["x","y"]):
            with self.subTest(at=at),self.assertRaises(ValueError):web_forecast._preview(c,known,at,"m","s","p")
        p,_=web_forecast._preview(c,known,"2024-01-03T02:00Z","m","s","p")
        self.assertEqual([h["time"] for h in p["history"]],["2024-01-02T02:00Z","2024-01-03T01:00Z"])
        valid=[{"time":h["time"],"value":"2"} for h in p["history"] if not h["available_in_audited_table"]]
        self.assertEqual(len(web_forecast._observations(p,valid,"utc")),2)
        for rows in ([],valid[::-1],valid+[valid[0]], [{"time":p["at"],"value":"2"},valid[1]],
                     [{**valid[0],"value":"NaN"},valid[1]]):
            with self.subTest(rows=rows),self.assertRaises(ValueError):web_forecast._observations(p,rows,"utc")

    def test_unconfirmed_and_exogenous_request_never_reads_source(self):
        fields={"revision":"r","private_revision":"p","plan_revision":"t","plan_sha256":"s","model_sha256":"m","at":"2024-01-03T01:00Z"}
        run={**fields,"preview_sha256":"x","observations":[],"actual_observed":True,"same_units":True}
        with patch.object(web_forecast,"_selection") as read:
            for edits in ({"same_units":False},{"actual_observed":False},{"at":None},{"temperature":1},{"horizon":3}):
                with self.assertRaises(ValueError):web_forecast.evaluate(None,{**run,**edits},run=True)
            with self.assertRaises(ValueError):web_forecast.evaluate(None,{**fields,"future_weather":{}},run=False)
            read.assert_not_called()
