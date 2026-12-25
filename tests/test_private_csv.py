import base64
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sqlite3
import tempfile
import threading
import unittest

from agentic_automl.web_desk import Desk
from agentic_automl.private_csv import MAX_PRIVATE_CSV
from agentic_automl.desk_prepare import _ready

RAW=b'\xef\xbb\xbfx,"size, mm",answer,group,note\r\n5,2,SECRET_ANSWER,17,private_note\r\n'


class PrivateCSVTest(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.db=Path(self.tmp.name)/"desk.sqlite"
        self.desk=Desk(self.db)
        r=self.desk.act("idea",{"revision":None,"goal":"我的材料实验"})
        for field,value in (("answer_kind","category"),("input_kind","table")):
            r=self.desk.act("answer",{"revision":r["revision"],"field":field,"value":value})
        self.rev=r["revision"]
        self.roles={"x":"number","size, mm":"number","answer":"answer","group":"group","note":"ignore"}

    def choose(self,raw=RAW,public=None,previous=None,desk=None):
        return (desk or self.desk).act("private-import",dict(revision=self.rev,source_revision=public,
            private_revision=previous,content_base64=base64.b64encode(raw).decode()))

    def decide(self,token,roles=None,**changes):
        return self.desk.act("private-roles",{"revision":self.rev,"private_revision":token,
            "roles":self.roles if roles is None else roles,"inputs_confirmed":True,"groups_confirmed":True,**changes})

    def test_header_only_private_bytes_roles_explicit_and_restart(self):
        r=self.choose()
        p=r["private_source"];token=p["private_revision"]
        self.assertEqual(p["columns"],["x","size, mm","answer","group","note"])
        self.assertIsNone(p["roles"])
        self.assertNotIn("SECRET_ANSWER",json.dumps(r))
        self.assertNotIn("private_note",json.dumps(r))
        for roles in ({**self.roles,"answer":"ignore"},{**self.roles,"note":"group"},{**self.roles,"unknown":"ignore"}):
            with self.assertRaises(ValueError):self.decide(token,roles)
        with self.assertRaises(ValueError):self.decide(token,inputs_confirmed=False)
        s=self.decide(token)
        self.assertEqual(s["private_source"]["roles"],self.roles)
        self.assertIs(s["training_started"],False); self.assertIs(s["training_permission"],False)
        self.assertEqual(Desk(self.db).read()["private_source"],s["private_source"])
        self.assertNotEqual(s["private_source"]["private_revision"],token)
        with self.assertRaises(ValueError):self.decide(token)
        with sqlite3.connect(self.db) as db:
            self.assertEqual(db.execute("SELECT snapshot FROM trialplot_private_csv_v1").fetchone()[0],RAW)
            saved=db.execute("SELECT roles FROM trialplot_private_csv_v1").fetchone()[0]
            db.execute("UPDATE trialplot_private_csv_v1 SET roles=?",(json.dumps({**self.roles,"x":"ignore"}).encode(),))
        with self.assertRaises(ValueError):self.desk.read()
        with sqlite3.connect(self.db) as db:db.execute("UPDATE trialplot_private_csv_v1 SET roles=?",(saved,))
        self.assertEqual(self.desk.read()["private_source"],s["private_source"])
        self.assertEqual(sorted(x.name for x in Path(self.tmp.name).iterdir()),["desk.sqlite"])

    def test_real_header_preview_does_not_parse_body_and_bounds_header(self):
        p=self.choose(b"a,b\n\xff")["private_source"]
        self.assertEqual(p["columns"],["a","b"])
        for bad in (b"",b"a,a\n",b"a,\n",b'bad,"unfinished',b"a,"+b"x"*257+b"\n",b"x\n"+b" "*(MAX_PRIVATE_CSV+1)):
            with self.assertRaises(ValueError):self.choose(bad,previous=p["private_revision"])
        self.assertEqual(self.desk.read()["private_source"],p)

    def test_private_switch_invalidates_public_and_stale_role_tokens(self):
        r=self.desk.act("source-select",dict(revision=self.rev,source_revision=None,source="raisin",target="Class"))
        old=r["current_source"]["source_revision"]
        for field in ("inputs","answer","evaluation"):
            r=self.desk.act("source-answer",dict(revision=self.rev,source_revision=r["current_source"]["source_revision"],field=field,value="yes"))
        old=r["current_source"]["source_revision"]
        with self.assertRaises(ValueError):self.choose()
        private=self.choose(public=old)["private_source"]
        self.assertIsNone(self.desk.read()["current_source"])
        with sqlite3.connect(self.db) as db:
            with self.assertRaises(ValueError):_ready(db,self.rev,old)
        with self.assertRaises(ValueError):self.desk.act("source-select",dict(revision=self.rev,source_revision=None,source="raisin",target="Class"))
        r=self.desk.act("source-select",dict(revision=self.rev,source_revision=None,private_revision=private["private_revision"],source="raisin",target="Class"))
        self.assertIsNone(r["private_source"])
        self.assertEqual(r["current_source"]["review"]["question"]["field"],"inputs")
        with self.assertRaises(ValueError):self.decide(private["private_revision"])
        with sqlite3.connect(self.db) as db:
            self.assertEqual(db.execute("SELECT snapshot,active FROM trialplot_private_csv_v1").fetchone(),(RAW,0))

    def test_two_instances_compare_and_swap(self):
        barrier=threading.Barrier(2)
        def submit(i):
            barrier.wait(timeout=5)
            try:return self.choose(raw=RAW+str(i).encode(),desk=Desk(self.db))
            except ValueError:return None
        with ThreadPoolExecutor(max_workers=2) as pool:rows=list(pool.map(submit,(1,2)))
        self.assertEqual(sum(x is not None for x in rows),1)
        p=self.desk.read()["private_source"]
        s=self.decide(p["private_revision"])
        p2=self.choose(previous=s["private_source"]["private_revision"])["private_source"]
        self.assertIsNone(p2["roles"])
        with self.assertRaises(ValueError):self.decide(s["private_source"]["private_revision"])
        # Idea revision changes: the earlier snapshot is never an active source.
        changed=self.desk.act("idea",{"revision":self.rev,"goal":"另一项实验"})
        self.assertIsNone(changed["private_source"])

    def test_other_route_roles(self):
        for route,opts,roles in (
          ("number",[("input_kind","table"),("numeric_answers","recorded")],{"x":"number","size, mm":"number","answer":"answer","group":"group","note":"ignore"}),
          ("forecast",[("input_kind","time-series"),("forecast_horizon","next"),("past_observations","available")],{"x":"time","size, mm":"ignore","answer":"answer","group":"ignore","note":"ignore"})):
            r=self.desk.read();r=self.desk.act("idea",{"revision":r["revision"],"goal":route})
            for field,value in [("answer_kind",route)]+opts:r=self.desk.act("answer",{"revision":r["revision"],"field":field,"value":value})
            self.rev=r["revision"];p=self.choose()["private_source"]
            bad={**roles,"note":"category"}
            with self.assertRaises(ValueError):self.decide(p["private_revision"],bad)
            self.assertEqual(self.decide(p["private_revision"],roles)["private_source"]["roles"],roles)
