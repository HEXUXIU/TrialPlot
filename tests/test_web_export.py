import csv
import io
import unittest

from agentic_automl.web_export import _guide,_clock
from agentic_automl.forecast_check import _minute_label
from agentic_automl.public_data import candidate


class ExportGuideTest(unittest.TestCase):
    def test_classification_is_header_only_and_contains_source_credit(self):
        c=candidate("raisin","Class")
        result=_guide("table-classification",{"input_columns":["a","b"],"environment":{"python":"3.12"}},"model.joblib","abc",c)
        self.assertEqual(result["input-template.csv"],b"a,b\n")
        self.assertIn(c["doi"],result["README.md"].decode())
        self.assertIn("check-bundle",result["README.md"].decode())
        self.assertIn("--trust-local-model",result["README.md"].decode())

    def test_private_guide_has_no_fabricated_source(self):
        result=_guide("table-classification",{"input_columns":["我的列"],"environment":{"python":"3.12"}},"model.joblib","abc",None)
        self.assertEqual(result["input-template.csv"],"我的列\n".encode())
        self.assertIn("自己选择的本地表格",result["README.md"].decode())
        self.assertNotIn("CC BY 4.0",result["README.md"].decode())

    def test_text_guide_contains_only_text_header_not_answers(self):
        r=_guide("text-classification",{"config":{"text_column":"body","categories":["PRIVATE_CLASS"]},
                 "dependencies":{"sklearn":"local"}},"text-model.joblib","abc",None)
        self.assertEqual(r["input-template.csv"],b"body\n")
        guide=r["README.md"].decode()
        self.assertIn("predict-text --bundle . --csv input-template.csv --trust-local-model",guide)
        self.assertNotIn("PRIVATE_CLASS",guide)
        self.assertIn("词表",guide)

    def test_rolling_template_has_only_earlier_labels_and_blank_answers(self):
        c=candidate("seoul-bike-hours","rented_bike_count")
        last=_minute_label("2018-11-30T23:00","local-label")
        manifest={"config":{"step_minutes":60,"lag_steps":[1,24,168],"time_basis":"local-label",
                            "last_audited_minute":last,"time_column":"time","target_column":"count"},
                  "dependencies":{"numpy":"2.0"}}
        r=_guide("rolling-forecast",manifest,"forecast-model.joblib","abc",c)
        rows=list(csv.reader(io.StringIO(r["history-template.csv"].decode())))
        self.assertEqual(rows,[["time","count"],["2018-11-24T00:00",""],["2018-11-30T00:00",""],["2018-11-30T23:00",""]])
        self.assertIn("--at 2018-12-01T00:00 --history history-template.csv",r["README.md"].decode())
        manifest["config"]["lag_steps"]=[]
        r=_guide("rolling-forecast",manifest,"forecast-model.joblib","abc",c)
        self.assertEqual(list(r),["README.md"])
        self.assertNotIn("--history",r["README.md"].decode())
        self.assertEqual(_clock(last,"utc"),"2018-11-30T23:00Z")

    def test_numeric_guide_has_no_values_and_correct_cli(self):
        c=candidate("building-energy","heating_load")
        r=_guide("numeric-prediction",{"feature_columns":["x","y"],"dependencies":{"numpy":"2.0"}},
                 "numeric-model.joblib","abc",c)
        self.assertEqual(r["input-template.csv"],b"x,y\n")
        self.assertIn("predict-numeric --bundle . --csv input-template.csv",r["README.md"].decode())
        self.assertIn(c["citation"],r["README.md"].decode())
