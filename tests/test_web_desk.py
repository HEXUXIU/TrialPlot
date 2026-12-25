import base64
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import io
import json
from pathlib import Path
import tempfile
import threading
import time
import unittest
from unittest.mock import patch
from http.client import HTTPConnection

from agentic_automl.web_desk import Desk,DeskServer
from agentic_automl.public_data import SOURCES,RAISIN_FEATURES
from agentic_automl.public_trial import DERIVED_PINS


class DeskTest(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.path=Path(self.tmp.name)/"desk.sqlite"
        self.desk=Desk(self.path)

    def test_real_idea_choices_pause_reopen_and_stale(self):
        self.assertEqual(self.desk.read()["state"],"empty_desk")
        self.assertFalse(self.path.exists())
        original="我想知道哪些纸片适合染色。"
        a=self.desk.act("idea",{"revision":None,"goal":original})
        self.assertEqual(a["question"]["field"],"answer_kind")
        b=self.desk.act("answer",{"revision":a["revision"],"field":"answer_kind","value":"category"})
        self.assertEqual(b["question"]["field"],"input_kind")
        c=self.desk.act("answer",{"revision":b["revision"],"field":"input_kind","value":"table"})
        self.assertEqual(c["state"],"idea_review_needed")
        paused=self.desk.act("pause",{"revision":c["revision"]})
        self.assertEqual(paused["state"],"paused")
        self.assertEqual(Desk(self.path).read()["idea"]["goal"],original)
        resumed=self.desk.act("resume",{"revision":paused["revision"]})
        self.assertEqual(resumed["state"],"idea_review_needed")
        self.assertNotEqual(resumed["revision"],c["revision"])
        with self.assertRaises(ValueError):
            self.desk.act("confirm",{"revision":c["revision"]})
        self.assertEqual(self.desk.read()["revision"],resumed["revision"])
        self.assertFalse(resumed["training_permission"])

    def test_wrong_question_refused_and_no_file_mutation(self):
        r=self.desk.act("idea",{"revision":None,"goal":"原始想法"})
        raw=self.path.read_bytes()
        with self.assertRaises(ValueError):
            self.desk.act("answer",{"revision":r["revision"],"field":"input_kind","value":"table"})
        self.assertEqual(raw,self.path.read_bytes())

    def test_real_source_card_one_question_refusal_reset_and_reopen(self):
        a=self.desk.act("idea",{"revision":None,"goal":"分辨葡萄干品种"})
        b=self.desk.act("answer",{"revision":a["revision"],"field":"answer_kind","value":"category"})
        c=self.desk.act("answer",{"revision":b["revision"],"field":"input_kind","value":"table"})
        self.assertEqual([(x["source"],x["answer_column"]) for x in c["source_choices"]],[("raisin","Class")])
        rev=c["revision"]
        d=self.desk.act("source-select",{"revision":rev,"source_revision":None,"source":"raisin","target":"Class"})
        card=d["current_source"]
        self.assertEqual(card["review"]["source_candidate"]["rows"],900)
        self.assertEqual(card["review"]["question"]["field"],"inputs")
        token=card["source_revision"]
        e=self.desk.act("source-answer",{"revision":rev,"source_revision":token,"field":"inputs","value":"yes"})
        with self.assertRaises(ValueError):
            self.desk.act("source-answer",{"revision":rev,"source_revision":token,"field":"answer","value":"no"})
        f=self.desk.act("source-answer",{"revision":rev,"source_revision":e["current_source"]["source_revision"],"field":"answer","value":"no"})
        self.assertEqual(f["current_source"]["review"]["state"],"source_does_not_match")
        self.assertEqual(Desk(self.path).read()["current_source"],f["current_source"])
        g=self.desk.act("source-reset",{"revision":rev,"source_revision":f["current_source"]["source_revision"]})
        self.assertEqual(g["current_source"]["review"]["question"]["field"],"inputs")
        self.assertEqual(g["idea"]["goal"],"分辨葡萄干品种")
        self.assertFalse(g["training_started"])

    def test_local_source_preparation_is_real_verified_and_not_overwritten(self):
        a=self.desk.act("idea",{"revision":None,"goal":"分辨葡萄干品种"})
        b=self.desk.act("answer",{"revision":a["revision"],"field":"answer_kind","value":"category"})
        c=self.desk.act("answer",{"revision":b["revision"],"field":"input_kind","value":"table"})
        rev=c["revision"]
        stream=io.StringIO(newline="")
        w=csv.writer(stream,lineterminator="\n");w.writerow([*RAISIN_FEATURES,"Class"])
        for i in range(80):w.writerow([i+j for j in range(7)]+["Kecimen" if i%2 else "Besni"])
        raw=stream.getvalue().encode();digest=hashlib.sha256(raw).hexdigest()
        spec=dict(SOURCES["raisin"],rows=80,bytes=len(raw),source_sha256=digest)
        with patch.dict(SOURCES,{"raisin":spec}),patch.dict(DERIVED_PINS,{("raisin","Class"):digest}):
            d=self.desk.act("source-select",{"revision":rev,"source_revision":None,"source":"raisin","target":"Class"})
            with self.assertRaises(ValueError):
                self.desk.act("source-prepare",{"revision":rev,"source_revision":d["current_source"]["source_revision"],"mode":"download"})
            for field in ("inputs","answer","evaluation"):
                d=self.desk.act("source-answer",{"revision":rev,"source_revision":d["current_source"]["source_revision"],"field":field,"value":"yes"})
            token=d["current_source"]["source_revision"]
            opts={"revision":rev,"source_revision":token,"mode":"file","content_base64":base64.b64encode(raw).decode()}
            with self.assertRaises(ValueError):
                self.desk.act("source-prepare",{**opts,"content_base64":"AA=="})
            self.assertFalse(self.desk.bundle_path(rev,token).exists())
            ready=self.desk.act("source-prepare",opts)
            self.assertEqual(ready["prepared_data"]["state"],"prepared_and_verified")
            self.assertEqual(ready["prepared_data"]["csv_sha256"],digest)
            self.assertEqual((self.desk.bundle_path(rev,token)/"data.csv").read_bytes(),raw)
            self.assertEqual(Desk(self.path).read()["prepared_data"],ready["prepared_data"])
            with self.assertRaises(ValueError):
                self.desk.act("source-prepare",opts)
            self.assertFalse(ready["training_started"])
            args={"revision":rev,"source_revision":token,"previous_plan":None}
            for invalid in (True,0,1000):
                with self.assertRaises(ValueError):
                    self.desk.act("trial-plan",{**args,"budget":invalid})
            planned=self.desk.act("trial-plan",{**args,"budget":16})
            plan=planned["trial_plan"]
            self.assertEqual(plan["training"],16)
            self.assertFalse(planned["training_started"])
            self.assertFalse(planned["training_permission"])
            self.assertEqual(Desk(self.path).read()["trial_plan"],plan)
            with self.assertRaises(ValueError):
                self.desk.act("trial-plan",{**args,"budget":17})
            next_plan=self.desk.act("trial-plan",{**args,"previous_plan":plan["sha256"],"budget":17})["trial_plan"]
            self.assertNotEqual(next_plan["sha256"],plan["sha256"])
            # Two local server instances using the same desk: one new draft
            # wins, the other is rejected rather than silently overwriting.
            barrier=threading.Barrier(2)
            def propose(budget):
                barrier.wait(timeout=5)
                try:
                    return Desk(self.path).act("trial-plan",{**args,"previous_plan":next_plan["sha256"],"budget":budget})["trial_plan"]
                except ValueError:
                    return None
            with ThreadPoolExecutor(max_workers=2) as pool:
                results=list(pool.map(propose,(18,19)))
            self.assertEqual(sum(r is not None for r in results),1)
            next_plan=next(r for r in results if r is not None)
            self.assertEqual(Desk(self.path).read()["trial_plan"],next_plan)
            pp=self.desk.bundle_path(rev,token).parent/"plan.json"
            before=pp.read_bytes()
            draft=json.loads(before)
            draft["native_draft"]["bundle"]="/tmp/other"
            pp.write_text(json.dumps(draft))
            self.assertEqual(self.desk.read()["trial_plan"]["state"],"plan_needs_review")
            with self.assertRaises(ValueError):
                self.desk.act("trial-plan",{**args,"previous_plan":next_plan["sha256"],"budget":16})
            pp.write_bytes(before)
            self.assertEqual(self.desk.read()["trial_plan"],next_plan)
            self.assertFalse(list(Path(self.tmp.name).rglob("*.joblib")))
            # Submit from two separate clients at the same moment; the single
            # accepted worker is deliberately blocked, then fails. The durable
            # status survives a fresh Desk and must not launch another run.
            call={"revision":rev,"source_revision":token,"plan_sha256":next_plan["sha256"]}
            begin=threading.Event();release=threading.Event();submit_barrier=threading.Barrier(2)
            def fail(*a,**kw):
                begin.set()
                if not release.wait(10):raise RuntimeError("test timed out")
                raise ValueError("deliberate test failure")
            def submit(_):
                submit_barrier.wait(timeout=5)
                try:
                    return Desk(self.path).act("trial-run",call)
                except ValueError:
                    return None
            with patch("agentic_automl.web_run.run_desk_trial",side_effect=fail) as runner:
                try:
                    with ThreadPoolExecutor(max_workers=2) as pool:
                        accepted=list(pool.map(submit,range(2)))
                    self.assertEqual(sum(r is not None for r in accepted),1)
                    self.assertTrue(begin.wait(5))
                    self.assertEqual(Desk(self.path).read()["trial_plan"]["state"],"run_submitted")
                    with self.assertRaises(ValueError):
                        self.desk.act("trial-plan",{**args,"previous_plan":next_plan["sha256"],"budget":20})
                    with self.assertRaises(ValueError):
                        self.desk.act("trial-run",call)
                finally:
                    release.set()
                for _ in range(100):
                    if Desk(self.path).read()["trial_plan"]["state"]=="run_not_verified":break
                    time.sleep(.05)
                else:self.fail("failed status was not persisted")
                self.assertEqual(runner.call_count,1)
                with self.assertRaises(ValueError):
                    Desk(self.path).act("trial-run",call)
            self.assertIsNone(self.desk.read()["training_started"])
            self.desk.act("source-reset",{"revision":rev,"source_revision":token})
            self.assertIsNone(self.desk.read()["prepared_data"])
            self.assertIsNone(self.desk.read()["trial_plan"])
            self.assertTrue(pp.exists())
            self.assertTrue(self.desk.bundle_path(rev,token).exists())

    def test_forecast_unsupported_keeps_original_goal(self):
        r=self.desk.act("idea",{"revision":None,"goal":"预测未来整整一个月"})
        for k,v in (("answer_kind","forecast"),("input_kind","time-series"),("forecast_horizon","multiple")):
            r=self.desk.act("answer",{"revision":r["revision"],"field":k,"value":v})
        self.assertEqual(r["state"],"research_open")
        self.assertEqual(r["idea"]["goal"],"预测未来整整一个月")
        self.assertFalse(r["training_started"])


class DeskHTTPTest(unittest.TestCase):
    def setUp(self):
        self.t=tempfile.TemporaryDirectory();self.addCleanup(self.t.cleanup)
        self.path=Path(self.t.name)/"desk.sqlite"
        self.server=DeskServer(self.path)
        self.worker=threading.Thread(target=self.server.serve_forever,daemon=True)
        self.worker.start()
        self.addCleanup(self.stop)

    def stop(self):
        self.server.shutdown();self.server.server_close();self.worker.join(5)

    def req(self,method,path,body=None,headers=None):
        h=HTTPConnection("127.0.0.1",self.server.server_port,timeout=5)
        try:
            h.request(method,path,body=body,headers=headers or {})
            r=h.getresponse()
            return r.status,r.read(),r.getheaders()
        finally:
            h.close()

    def test_local_serve_and_exact_mutation_contract(self):
        status,html,headers=self.req("GET","/")
        self.assertEqual(status,200)
        self.assertIn(self.server.token.encode(),html)
        self.assertIn(("Cache-Control","no-store"),headers)
        self.assertEqual(self.req("GET","/desk.css")[0],200)
        self.assertEqual(self.req("GET","/desk.js")[0],200)
        h={"X-Desk-Token":self.server.token}
        self.assertEqual(self.req("GET","/api/desk",headers=h)[0],200)
        self.assertFalse(self.path.exists())
        h.update({"Content-Type":"application/json","Origin":self.server.origin})
        body=json.dumps({"revision":None,"goal":"测量小实验"})
        code,b,_=self.req("POST","/api/idea",body,h)
        self.assertEqual(code,200)
        self.assertEqual(json.loads(b)["idea"]["goal"],"测量小实验")
        self.assertTrue(self.path.exists())
        self.assertEqual(self.req("POST","/api/idea",body,h)[0],409)
        self.assertEqual(json.loads(self.req("GET","/api/desk",headers=h)[1])["idea"]["goal"],"测量小实验")

    def test_download_is_explicit_local_post_and_requires_a_verified_result(self):
        body=json.dumps({"revision":None,"source_revision":None,"plan_sha256":"0"*64})
        headers={"Content-Type":"application/json","Origin":self.server.origin}
        self.assertEqual(self.req("POST","/api/model-download",body,headers)[0],403)
        headers["X-Desk-Token"]=self.server.token
        self.assertEqual(self.req("GET","/api/model-download",headers=headers)[0],404)
        headers["Origin"]="https://example.invalid"
        self.assertEqual(self.req("POST","/api/model-download",body,headers)[0],403)
        headers["Origin"]=self.server.origin
        self.assertEqual(self.req("POST","/api/model-download",body,headers)[0],409)
        self.assertFalse(self.path.exists())

    def test_post_requires_the_local_session_and_origin(self):
        raw=json.dumps({"revision":None,"goal":"不会保存"})
        h={"Content-Type":"application/json","Origin":self.server.origin}
        self.assertEqual(self.req("POST","/api/idea",raw,h)[0],403)
        h["X-Desk-Token"]=self.server.token
        h["Origin"]="https://example.invalid"
        self.assertEqual(self.req("POST","/api/idea",raw,h)[0],403)
        self.assertFalse(self.path.exists())
