import base64
from pathlib import Path
import sqlite3
import tempfile
import unittest

from agentic_automl.desk_success import _checked,compare_conditions
from agentic_automl.web_desk import Desk


class SuccessConditions(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.path=Path(self.tmp.name)/"desk.sqlite";self.desk=Desk(self.path)

    def idea(self,kind="category",inp="table"):
        a=self.desk.act("idea",{"revision":None,"goal":"研究自己的材料"})
        for f,v in [("answer_kind",kind),("input_kind",inp)]:
            a=self.desk.act("answer",{"revision":a["revision"],"field":f,"value":v})
        return a["revision"]

    def test_explicit_context_and_threshold_persist_stale_clear_and_new_idea(self):
        rev=self.idea()
        req={"revision":rev,"previous_token":None,"note":"自己的核验标准\n第二行","target":"090.000"}
        self.assertIsNone(self.desk.read()["success_conditions"])
        a=self.desk.act("success-conditions",req)
        c=a["success_conditions"]
        self.assertEqual(c["target"],"90")
        self.assertEqual(c["note"],req["note"])
        self.assertEqual(c,Desk(self.path).read()["success_conditions"])
        self.assertIsNone(a["success_comparison"])
        with self.assertRaises(ValueError):self.desk.act("success-conditions",req)
        b=self.desk.act("success-conditions",{**req,"previous_token":c["token"],"note":"","target":None})
        self.assertNotEqual(b["success_conditions"]["token"],c["token"])
        self.assertIsNone(b["success_conditions"]["target"])
        self.assertFalse(self.desk.work.exists())
        self.assertFalse(a["training_started"])
        self.desk.act("idea",{"revision":rev,"goal":"另一项研究"})
        self.assertIsNone(self.desk.read()["success_conditions"])
        with self.assertRaises(ValueError):self.desk.act("success-conditions",req)

    def test_conditions_cannot_be_set_or_changed_after_selecting_data(self):
        rev=self.idea()
        c=self.desk.act("success-conditions",{"revision":rev,"previous_token":None,"note":"条件","target":"80"})["success_conditions"]
        self.desk.act("private-import",{"revision":rev,"source_revision":None,"private_revision":None,
                                       "content_base64":base64.b64encode(b"x,y\n").decode()})
        with self.assertRaises(ValueError):
            self.desk.act("success-conditions",{"revision":rev,"previous_token":c["token"],"note":"事后标准","target":"40"})
        self.assertEqual(self.desk.read()["success_conditions"],c)
        self.assertIsNone(self.desk.read()["success_comparison"])
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/"second.sqlite";desk=Desk(path)
            a=desk.act("idea",{"revision":None,"goal":"分葡萄干"})
            for f,v in [("answer_kind","category"),("input_kind","table")]:
                a=desk.act("answer",{"revision":a["revision"],"field":f,"value":v})
            desk.act("source-select",{"revision":a["revision"],"source_revision":None,"source":"raisin","target":"Class"})
            with self.assertRaises(ValueError):desk.act("success-conditions",{"revision":a["revision"],"previous_token":None,"note":"","target":"90"})

    def test_tampered_condition_explicitly_needs_review(self):
        rev=self.idea("category","text")
        self.desk.act("success-conditions",{"revision":rev,"previous_token":None,"note":"条件","target":"70"})
        with sqlite3.connect(self.path) as db:db.execute("UPDATE trialplot_success_v1 SET content=?",(b"tampered",))
        self.assertEqual(self.desk.read()["success_conditions"],{"state":"needs_review"})
        self.assertIsNone(self.desk.read()["success_comparison"])

    def test_metric_contract_and_exact_threshold_boundaries(self):
        for route in ("table-classification","text-classification","numeric-prediction","one-step-forecast"):
            c={"state":"saved",**_checked(route,"","90" if route.endswith("classification") else "0.125")}
            kind="rolling-forecast" if route=="one-step-forecast" else route
            if route.endswith("classification"):
                self.assertEqual(compare_conditions(c,{"metrics":{"balanced_accuracy":0.9}},kind)["state"],"met")
                self.assertEqual(compare_conditions(c,{"metrics":{"balanced_accuracy":0.899999999999}},kind)["state"],"not_met")
            else:
                self.assertEqual(compare_conditions(c,{"metrics":{"mae":0.125}},kind)["state"],"met")
                self.assertEqual(compare_conditions(c,{"metrics":{"mae":0.1250001}},kind)["state"],"not_met")
            self.assertEqual(compare_conditions(c,{"metrics":{}},kind)["state"],"not_verified")
            self.assertEqual(compare_conditions(c,{"metrics":{"mae":0,"balanced_accuracy":1}},"other")["state"],"not_verified")
            for bad in (0,True,"NaN","inf","1e8","-1","1.1234567"," 5 "):
                with self.subTest(bad=bad),self.assertRaises(ValueError):_checked(route,"",bad)
        with self.assertRaises(ValueError):_checked("table-classification","","100.000001")
        with self.assertRaises(ValueError):_checked("image-classification","","90")
        for v in (float("nan"),float("inf"),True,-1,1.1):
            self.assertEqual(compare_conditions({"state":"saved",**_checked("table-classification","","90")},
                         {"metrics":{"balanced_accuracy":v}},"table-classification")["state"],"not_verified")
