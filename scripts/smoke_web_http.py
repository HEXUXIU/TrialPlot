"""Installed local HTTP flow, distinct from the full Chromium UI smoke."""
import argparse
import base64
import hashlib
from http.client import HTTPConnection
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile


def smoke(python,source_file=None):
    with tempfile.TemporaryDirectory(prefix="trialplot-web-http-") as td:
        root=Path(td)
        db=root/"desk.sqlite"
        proc=subprocess.Popen([python,"-I","-m","agentic_automl","desk","--state-file",str(db)],
                              cwd=root,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True)
        try:
            line=proc.stdout.readline()
            match=re.search(r"http://127\.0\.0\.1:(\d+)",line)
            if match is None:
                raise AssertionError(line+proc.stderr.read())
            port=int(match[1]);origin=match[0]
            headers={}
            def req(method,path,body=None,status=200):
                c=HTTPConnection("127.0.0.1",port,timeout=30)
                try:
                    c.request(method,path,body=body,headers=headers)
                    r=c.getresponse();raw=r.read()
                    assert r.status==status,(r.status,raw[:300])
                    return raw
                finally:c.close()
            html=req("GET","/")
            token=re.search(rb'<meta name="desk-token" content="([^"]+)">',html)[1].decode()
            assets={"desk.css":hashlib.sha256(req("GET","/desk.css")).hexdigest(),
                    "desk.js":hashlib.sha256(req("GET","/desk.js")).hexdigest()}
            headers.update({"X-Desk-Token":token,"Origin":origin,"Content-Type":"application/json"})
            state=json.loads(req("GET","/api/desk"));states=[state["state"]];source_states=[]
            assert state["state"]=="empty_desk" and not db.exists()
            goal="我想知道哪些纸片适合染色。"
            def act(action,**choices):
                nonlocal state
                state=json.loads(req("POST","/api/"+action,json.dumps({"revision":state["revision"],**choices})))
                assert not state["training_permission"] and not state["training_started"]
                assert state["idea"]["goal"]==goal
                states.append(state["state"])
                if state.get("current_source"):
                    review=state["current_source"]["review"]
                    source_states.append([review["state"],(review["question"] or {}).get("field")])
            act("idea",goal=goal)
            act("answer",field="answer_kind",value="category")
            act("answer",field="input_kind",value="table")
            old=state["revision"]
            act("pause")
            state=json.loads(req("GET","/api/desk"))
            assert state["state"]=="paused"
            act("resume")
            req("POST","/api/confirm",json.dumps({"revision":old}),status=409)
            act("confirm")
            assert state["state"]=="sample_review_needed"
            assert state["environment_checked"]
            assert state["source_choices"][0]["source"]=="raisin"
            act("source-select",source_revision=None,source="raisin",target="Class")
            old_source=state["current_source"]["source_revision"]
            act("source-answer",source_revision=old_source,field="inputs",value="yes")
            req("POST","/api/source-answer",json.dumps({"revision":state["revision"],"source_revision":old_source,
                     "field":"answer","value":"no"}),status=409)
            act("source-answer",source_revision=state["current_source"]["source_revision"],field="answer",value="no")
            assert state["current_source"]["review"]["state"]=="source_does_not_match"
            act("source-reset",source_revision=state["current_source"]["source_revision"])
            for field in ("inputs","answer","evaluation"):
                act("source-answer",source_revision=state["current_source"]["source_revision"],field=field,value="yes")
            state=json.loads(req("GET","/api/desk"))
            assert state["current_source"]["review"]["state"]=="source_review_ready"
            assert state["current_source"]["review"]["source_candidate"]["rows"]==900
            prepared=False
            if source_file is not None:
                raw=source_file.read_bytes()
                opts={"revision":state["revision"],"source_revision":state["current_source"]["source_revision"],"mode":"file"}
                req("POST","/api/source-prepare",json.dumps({**opts,"content_base64":"AA=="}),status=409)
                act("source-prepare",source_revision=opts["source_revision"],mode="file",content_base64=base64.b64encode(raw).decode())
                state=json.loads(req("GET","/api/desk"))
                assert state["prepared_data"]["state"]=="prepared_and_verified"
                assert state["prepared_data"]["rows"]==900
                assert state["prepared_data"]["csv_sha256"]=="47d7b6ae8b3b89d2349f3794a446e0196b3f9f140917920280273ded3f44dc83"
                req("POST","/api/source-prepare",json.dumps({**opts,"content_base64":base64.b64encode(raw).decode()}),status=409)
                prepared=True
                proposal={"revision":state["revision"],"source_revision":opts["source_revision"],"previous_plan":None}
                for invalid in (0,1000,True):
                    req("POST","/api/trial-plan",json.dumps({**proposal,"budget":invalid}),status=409)
                act("trial-plan",source_revision=opts["source_revision"],previous_plan=None,budget=80)
                first=state["trial_plan"]
                assert (first["training"],first["training_pool"],first["validation"],first["review"])==(80,540,180,180),first
                assert json.loads(req("GET","/api/desk"))["trial_plan"]==first
                req("POST","/api/trial-plan",json.dumps({**proposal,"budget":90}),status=409)
                act("trial-plan",source_revision=opts["source_revision"],previous_plan=first["sha256"],budget=90)
                second=state["trial_plan"]
                assert second["training"]==90 and second["sha256"]!=first["sha256"]
                req("POST","/api/trial-plan",json.dumps({**proposal,"previous_plan":first["sha256"],"budget":80}),status=409)
                act("trial-plan",source_revision=opts["source_revision"],previous_plan=second["sha256"],budget=80)
                assert state["trial_plan"]["sha256"] not in (first["sha256"],second["sha256"])
                assert json.loads(req("GET","/api/desk"))["trial_plan"]==state["trial_plan"]
                assert list(root.glob("desk.sqlite.trialplot/*/*/data/data.csv"))
                assert not list(root.rglob("*.joblib"))
            else:
                assert list(root.iterdir())==[db]
            version=subprocess.check_output([python,"-I","-c","import sys; print(sys.version.split()[0])"],text=True).strip()
            return {"python":version,"states":states,"assets":assets,"stale_refused":True,
                    "only_state_file":not prepared,"prepared_data":state.get("prepared_data"),"trial_plan":state.get("trial_plan"),"training_started":False,"source_states":source_states,"source_review_state":state["current_source"]["review"]["state"],"source_rows":state["current_source"]["review"]["source_candidate"]["rows"]}
        finally:
            proc.terminate()
            try:proc.wait(5)
            except subprocess.TimeoutExpired:proc.kill();proc.wait()


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--python",default=sys.executable)
    p.add_argument("--source-file",type=Path)
    a=p.parse_args()
    print(json.dumps(smoke(a.python,a.source_file),ensure_ascii=False,sort_keys=True,indent=2))
