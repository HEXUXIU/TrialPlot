import base64
import csv
from concurrent.futures import ThreadPoolExecutor
import io
from pathlib import Path
import sqlite3
import tempfile
import threading
import unittest

from agentic_automl.web_desk import Desk
from agentic_automl.private_checks import PrivateAuditError


class PrivateChecksTest(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.db=Path(self.tmp.name)/"desk.sqlite";self.desk=Desk(self.db)

    def setup_table(self,raw,roles,kind="category",inp=None):
        state=self.desk.read()
        r=self.desk.act("idea",{"revision":state["revision"],"goal":"我的实验 "+kind})
        axes=[("answer_kind",kind),("input_kind",inp or ("time-series" if kind=="forecast" else "table"))]
        if kind=="number":axes.append(("numeric_answers","recorded"))
        if kind=="forecast":axes.extend([("forecast_horizon","next"),("past_observations","available")])
        for field,value in axes:
            r=self.desk.act("answer",{"revision":r["revision"],"field":field,"value":value})
        self.rev=r["revision"]
        r=self.desk.act("private-import",{"revision":self.rev,"source_revision":None,"private_revision":None,
                      "content_base64":base64.b64encode(raw).decode()})
        r=self.desk.act("private-roles",{"revision":self.rev,"private_revision":r["private_source"]["private_revision"],
                      "roles":roles,"inputs_confirmed":True,"groups_confirmed":True})
        self.source=r["private_source"]["private_revision"]
        return r

    def audit(self,choices=None,**changes):
        return self.desk.act("private-audit",{"revision":self.rev,"private_revision":self.source,
               "previous_audit":None,"previous_plan":None,"choices":choices or {},**changes})["private_source"]["trial"]

    def plan(self,audit,choices,**changes):
        return self.desk.act("private-plan",{"revision":self.rev,"private_revision":self.source,
               "audit_revision":audit["audit_revision"],"previous_plan":None,"choices":choices,**changes})["private_source"]["trial"]

    def test_category_native_counts_explicit_budget_and_stale_cases(self):
        raw=b"x,answer,note\n"+b"".join(f"{i},{i%2},PRIVATE_MARKER\n".encode() for i in range(100))
        self.setup_table(raw,{"x":"number","answer":"answer","note":"ignore"})
        t=self.audit()
        a=t["audit"];self.assertEqual((a["training_pool"],a["validation"],a["review"]),(60,20,20))
        with self.assertRaises(ValueError):self.plan(t,{"budget":True})
        with self.assertRaises(ValueError):self.plan(t,{"budget":61})
        p=self.plan(t,{"budget":20})
        self.assertEqual(p["plan"]["training"],20)
        with self.assertRaises(ValueError):self.plan(t,{"budget":30})
        with self.assertRaises(ValueError):self.audit(previous_audit=t["audit_revision"])
        self.assertEqual(Desk(self.db).read()["private_source"]["trial"],p)
        self.assertFalse(Desk(self.db).read()["training_started"])
        self.assertFalse(list(Path(self.tmp.name).rglob("*.joblib")))
        with sqlite3.connect(self.db) as db:db.execute("UPDATE trialplot_private_check_v1 SET audit=?",(b'{}',))
        self.assertEqual(self.desk.read()["private_source"]["trial"]["state"],"audit_needs_review")
        roles=self.desk.read()["private_source"]["roles"]
        r=self.desk.act("private-roles",{"revision":self.rev,"private_revision":self.source,"roles":roles,
                   "inputs_confirmed":True,"groups_confirmed":True})
        self.assertIsNone(r["private_source"]["trial"])

    def test_two_instances_cannot_silently_replace_an_audit_or_plan(self):
        raw=b"x,answer\n"+b"".join(f"{i},{i%2}\n".encode() for i in range(100))
        self.setup_table(raw,{"x":"number","answer":"answer"})
        audit={"revision":self.rev,"private_revision":self.source,"previous_audit":None,"previous_plan":None,"choices":{}}
        def compete(action,body_options):
            barrier=threading.Barrier(2)
            def send(body):
                barrier.wait(timeout=5)
                try:return Desk(self.db).act(action,body)["private_source"]["trial"]
                except ValueError:return None
            with ThreadPoolExecutor(max_workers=2) as pool:results=list(pool.map(send,body_options))
            self.assertEqual(sum(r is not None for r in results),1)
            return next(r for r in results if r is not None)
        t=compete("private-audit",(audit,audit))
        assert t is not None
        base={"revision":self.rev,"private_revision":self.source,"audit_revision":t["audit_revision"],"previous_plan":None}
        p=compete("private-plan",({**base,"choices":{"budget":20}},{**base,"choices":{"budget":30}}))
        self.assertEqual(Desk(self.db).read()["private_source"]["trial"],p)
        self.assertFalse(list(Path(self.tmp.name).rglob("*.joblib")))

    def test_submit_once_and_verify_tamper(self):
        import time
        from hashlib import sha256
        raw=b"x,answer\n"+b"".join(f"{i},{i%2}\n".encode() for i in range(100))
        self.setup_table(raw,{"x":"number","answer":"answer"})
        t=self.audit();p=self.plan(t,{"budget":20})
        req=dict(revision=self.rev,private_revision=self.source,audit_revision=p["audit_revision"],
                 plan_revision=p["plan_revision"],plan_sha256=p["plan_sha256"])
        with self.assertRaises(ValueError):self.desk.act("private-run",{**req,"plan_sha256":"0"*64})
        barrier=threading.Barrier(2)
        def send(_):
            barrier.wait(timeout=5)
            try:Desk(self.db).act("private-run",req);return True
            except ValueError:return False
        with ThreadPoolExecutor(max_workers=2) as pool:
            self.assertEqual(sum(pool.map(send,range(2))),1)
        with self.assertRaises(ValueError):self.plan(t,{"budget":30},previous_plan=p["plan_revision"])
        with self.assertRaises(ValueError):self.audit(previous_audit=t["audit_revision"],previous_plan=p["plan_revision"])
        for _ in range(200):
            v=Desk(self.db).read()["private_source"]["trial"]["execution"]
            if v["state"]!="run_submitted":break
            time.sleep(.1)
        self.assertEqual(v["state"],"run_complete")
        result=v["result"];model=Path(result["model_folder"])/result["model_file"]
        self.assertEqual(sha256(model.read_bytes()).hexdigest(),result["model_sha256"])
        model.write_bytes(model.read_bytes()+b"changed")
        self.assertEqual(Desk(self.db).read()["private_source"]["trial"]["execution"]["state"],"run_not_verified")
        self.assertIsNone(Desk(self.db).read()["training_started"])

    def test_warning_requires_explicit_followup(self):
        raw=b"x,coded,answer\n"+b"".join(f"{i},{i%2},{i%2}\n".encode() for i in range(100))
        self.setup_table(raw,{"x":"number","coded":"number","answer":"answer"})
        t=self.audit();self.assertIn("exact_answer_codes",t["audit"]["warnings"])
        with self.assertRaises(ValueError):self.plan(t,{"budget":20})
        p=self.plan(t,{"budget":20,"warnings_reviewed":True})
        self.assertIsNotNone(p["plan"])

    def test_numeric_grouping_and_bad_record(self):
        raw=b"x,answer,group\n"+b"".join(f"{i},{i*2},{i//10}\n".encode() for i in range(100))
        self.setup_table(raw,{"x":"number","answer":"answer","group":"group"},"number")
        t=self.audit();self.assertEqual(t["audit"]["groups_per_partition"],[6,2,2]);self.assertEqual(t["audit"]["training_pool"],60)
        self.assertEqual(self.plan(t,{"budget":30})["plan"]["review"],20)
        self.setup_table(b"x,answer\n1,SECRET_INVALID\n",{"x":"number","answer":"answer"},"number")
        with self.assertRaises(PrivateAuditError) as exc:self.audit()
        self.assertNotIn("SECRET_INVALID",str(exc.exception));self.assertIsNone(self.desk.read()["private_source"]["trial"])

    def test_forecast_explicit_step_time_history_and_plan(self):
        from datetime import datetime,timedelta
        o=io.StringIO();w=csv.writer(o);w.writerow(["time","value"])
        for i in range(120):w.writerow([(datetime(2020,1,1)+timedelta(hours=i)).isoformat(timespec="minutes"),i])
        self.setup_table(o.getvalue().encode(),{"time":"time","value":"answer"},"forecast")
        choices=dict(time_basis="local-label",step_minutes=60,validation_start="2020-01-04T00:00",
                     review_start="2020-01-05T00:00",lag_steps=[1,24])
        t=self.audit(choices);a=t["audit"]
        self.assertEqual((a["training_pool"],a["validation"],a["review"],a["missing_history"]),(48,24,24,24))
        with self.assertRaises(ValueError):self.plan(t,{"use_all_eligible_history":1})
        p=self.plan(t,{"use_all_eligible_history":True});self.assertEqual(p["plan"]["training"],48)
        with self.assertRaises(ValueError):self.audit({**choices,"step_minutes":30},previous_audit=t["audit_revision"])
        new=self.audit(choices,previous_audit=t["audit_revision"],previous_plan=p["plan_revision"])
        self.assertIsNone(new["plan"]);self.assertNotEqual(new["audit_revision"],t["audit_revision"])

    def test_text_roles_native_counts_and_no_training(self):
        raw=b"body,answer,origin,unused\n" + (
            "SENSITIVE_A,PRIVATE_Y,hidden-sample,no-show\n"
            "sensitive_a,PRIVATE_Y,review,no-show\n"
            "Other,PRIVATE_N,hidden-sample,no-show\n"
            "Third,,review,no-show\n").encode()
        self.setup_table(raw,{"body":"text","answer":"answer","origin":"source","unused":"ignore"},inp="text")
        for bad in ({},{"text_policy":"other","review_source":None},{"text_policy":"verbatim","review_source":True}):
            with self.assertRaises(ValueError):self.audit(bad)
        t=self.audit({"text_policy":"verbatim","review_source":"review"})
        a=t["audit"]
        self.assertTrue(a["audit_only"])
        self.assertEqual((a["rows"],a["known_answers"],a["blank_answers"],a["classes"]),(4,3,1,2))
        self.assertEqual(a["exact_text"]["groups_overlapping_reserved_source"],0)
        self.assertEqual(a["normalized_text"]["groups_overlapping_reserved_source"],1)
        self.assertEqual(a["source_partitions"]["reserved_source"]["records"],2)
        import json
        visible=json.dumps(self.desk.read())
        for value in ("SENSITIVE_A","PRIVATE_Y","hidden-sample","no-show"):
            self.assertNotIn(value,visible)
        with self.assertRaises(ValueError):self.plan(t,{"budget":2})
        with self.assertRaises(ValueError):
            self.desk.act("private-run",dict(revision=self.rev,private_revision=self.source,audit_revision=t["audit_revision"],plan_revision=None,plan_sha256=None))
        self.assertFalse(self.desk.read()["training_started"])
        self.assertEqual(self.desk.read()["private_source"]["trial"],t)
        with self.assertRaises(ValueError):self.audit({"text_policy":"normalized","review_source":"review"})
        u=self.audit({"text_policy":"normalized","review_source":None},previous_audit=t["audit_revision"])
        self.assertIsNone(u["audit"]["source_partitions"])
        self.assertIsNone(u["plan"])
        self.assertFalse(list(Path(self.tmp.name).rglob("*.joblib")))

    def test_text_invalid_body_and_no_implicit_source(self):
        self.setup_table(b"body,answer\n\xff,PRIVATE_Y\n",{"body":"text","answer":"answer"},inp="text")
        with self.assertRaises(ValueError):self.audit({"text_policy":"verbatim","review_source":"collection"})
        with self.assertRaises(PrivateAuditError) as caught:self.audit({"text_policy":"verbatim","review_source":None})
        self.assertNotIn("PRIVATE_Y",str(caught.exception))
        self.assertIsNone(self.desk.read()["private_source"]["trial"])

    def test_text_native_draft_counts_and_only_current_plan_can_execute(self):
        raw=b"body,answer,origin\n"+b"".join(
            f"secret text {origin} {j} {k},PRIVATE_{j},{origin}\n".encode()
            for origin in ("train-origin","review") for j in range(2) for k in range(20)
        )+b"Cross text,PRIVATE_0,train-origin\ncross text,PRIVATE_0,review\n"
        self.setup_table(raw,{"body":"text","answer":"answer","origin":"source"},inp="text")
        t=self.audit({"text_policy":"verbatim","review_source":"review"})
        choice=dict(validation_per_category=4,review_per_category=None,training_per_category=8,
                    one_per_normalized_group=False,exclude_cross_source_repeats=False)
        with self.assertRaises(PrivateAuditError):self.plan(t,choice)
        with self.assertRaises(ValueError):self.plan(t,{**choice,"training_per_category":True})
        with self.assertRaises(PrivateAuditError):self.plan(t,{**choice,"exclude_cross_source_repeats":True,"training_per_category":17})
        p=self.plan(t,{**choice,"exclude_cross_source_repeats":True})
        draft=p["plan"]["native"]
        self.assertEqual((p["plan"]["training"],p["plan"]["validation"],p["plan"]["review"]),(16,8,40))
        self.assertEqual(draft["excluded_cross_source_records"],2)
        self.assertFalse(draft["training_started"])
        import json
        text=json.dumps(self.desk.read())
        for v in ("secret text","PRIVATE_","train-origin","Cross text"):self.assertNotIn(v,text)
        with self.assertRaises(ValueError):self.plan(t,{**choice,"exclude_cross_source_repeats":True})
        with self.assertRaises(ValueError):
            self.desk.act("private-run",dict(revision=self.rev,private_revision=self.source,
                audit_revision=p["audit_revision"],plan_revision=p["plan_revision"],plan_sha256="0"*64))
        self.assertFalse(self.desk.read()["training_started"])
        self.assertEqual(Desk(self.db).read()["private_source"]["trial"]["plan"],p["plan"])
        self.assertFalse(list(Path(self.tmp.name).rglob("*.joblib")))
        new=self.audit({"text_policy":"normalized","review_source":None},
                       previous_audit=t["audit_revision"],previous_plan=p["plan_revision"])
        self.assertIsNone(new["plan"])
        self.assertIsNone(new["audit"]["source_partitions"])
        p2=self.plan(new,{**choice,"exclude_cross_source_repeats":True,"review_per_category":4})
        self.assertEqual(p2["plan"]["review"],8)
        req=dict(revision=self.rev,private_revision=self.source,audit_revision=p2["audit_revision"],
                 plan_revision=p2["plan_revision"],plan_sha256=p2["plan_sha256"])
        self.desk.act("private-run",req)
        with self.assertRaises(ValueError):self.desk.act("private-run",req)
        import time
        for _ in range(250):
            trial=Desk(self.db).read()["private_source"]["trial"]
            if trial["execution"]["state"]!="run_submitted":break
            time.sleep(.1)
        self.assertEqual(trial["execution"]["state"],"run_complete")
        result=trial["execution"]["result"]
        self.assertEqual(result["review_records"],8)
        self.assertNotIn("PRIVATE_",json.dumps(result))
        model=Path(result["model_folder"])/"text-model.joblib"
        model.write_bytes(model.read_bytes()+b"changed")
        self.assertEqual(Desk(self.db).read()["private_source"]["trial"]["execution"]["state"],"run_not_verified")
