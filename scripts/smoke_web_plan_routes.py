"""Actual three pinned public sources through installed loopback desk endpoints.

No training or network to dataset hosts. Each proposal is rebuilt on restart.
"""
import argparse
import base64
import json
from http.client import HTTPConnection
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time
import hashlib

from smoke_desk_trial import CASES


class LocalDesk:
    def __init__(self, python, root):
        self.proc = subprocess.Popen([python,"-I","-m","agentic_automl","desk","--state-file",str(root/"desk.sqlite")],
             cwd=root,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True)
        line = self.proc.stdout.readline()
        match = re.search(r"http://127\.0\.0\.1:(\d+)",line)
        if not match:
            raise AssertionError(line+self.proc.stderr.read())
        self.port=int(match[1]); self.headers={}
        html=self.request("GET","/")
        self.headers={"X-Desk-Token":re.search(rb'<meta name="desk-token" content="([^"]+)">',html)[1].decode(),
                      "Origin":match[0],"Content-Type":"application/json"}

    def close(self):
        self.proc.terminate()
        try:self.proc.wait(5)
        except subprocess.TimeoutExpired:self.proc.kill();self.proc.wait()
        self.proc.stdout.close();self.proc.stderr.close()

    def request(self,method,path,body=None,status=200):
        conn=HTTPConnection("127.0.0.1",self.port,timeout=40)
        try:
            conn.request(method,path,None if body is None else json.dumps(body),headers=self.headers)
            response=conn.getresponse();raw=response.read()
            assert response.status==status,(path,response.status,raw[:250])
            return raw if path=="/" else json.loads(raw)
        finally:conn.close()


def smoke(python,sources,train=False):
    records=[]
    for source,case in zip(sources,CASES):
        name,target,goal,answer,inp,opts,_,pin=case
        with tempfile.TemporaryDirectory(prefix="trialplot-web-plan-") as td:
            root=Path(td);desk=LocalDesk(python,root)
            try:
                state=desk.request("GET","/api/desk")
                def act(action,**kwargs):
                    nonlocal state
                    state=desk.request("POST","/api/"+action,{"revision":state["revision"],**kwargs})
                    assert state["idea"]["goal"]==goal
                    assert state["training_permission"] is False and state["training_started"] is False
                act("idea",goal=goal)
                for field,value in [("answer_kind",answer),("input_kind",inp),
                    *[(k.removeprefix("--").replace("-","_"),v) for k,v in zip(opts[::2],opts[1::2])]]:
                    act("answer",field=field,value=value)
                act("confirm")
                act("source-select",source_revision=None,source=name,target=target)
                for field in ("inputs","answer","evaluation"):
                    act("source-answer",source_revision=state["current_source"]["source_revision"],field=field,value="yes")
                src=state["current_source"]["source_revision"];rev=state["revision"]
                act("source-prepare",source_revision=src,mode="file",content_base64=base64.b64encode(source.read_bytes()).decode())
                assert state["prepared_data"]["csv_sha256"]==pin
                args={"source_revision":src,"previous_plan":None}
                if answer=="forecast":
                    choices=dict(validation_start="2018-08-01T00:00",review_start="2018-10-01T00:00",
                                 lag_steps=[1,24,168],use_all_eligible_history=True)
                    invalid={**choices,"use_all_eligible_history":False}
                    expected=(5664,5664,1464,1464)
                else:
                    choices=dict(budget=80);invalid=dict(budget=0)
                    expected=(80,540,180,180) if answer=="category" else (80,512,128,128)
                desk.request("POST","/api/trial-plan",{"revision":rev,**args,**invalid},status=409)
                act("trial-plan",**args,**choices)
                first=state["trial_plan"]
                fields=("training","training_pool","validation","review")
                assert tuple(first[k] for k in fields)==expected,first
                desk.request("POST","/api/trial-plan",{"revision":rev,**args,**choices},status=409)
            finally:desk.close()
            desk=LocalDesk(python,root)
            try:
                state=desk.request("GET","/api/desk")
                assert state["trial_plan"]==first
                result=None
                if train:
                    submit={"revision":rev,"source_revision":src,"plan_sha256":first["sha256"]}
                    desk.request("POST","/api/trial-run",{**submit,"plan_sha256":"0"*64},status=409)
                    assert not list(root.rglob("*.joblib"))
                    state=desk.request("POST","/api/trial-run",submit)
                    assert state["trial_plan"]["state"] in ("run_submitted","run_complete"),state["trial_plan"]
                    desk.request("POST","/api/trial-run",submit,status=409)
                    desk.request("POST","/api/trial-plan",{"revision":rev,**args,"previous_plan":first["sha256"],**choices},status=409)
                    for _ in range(240):
                        state=desk.request("GET","/api/desk")
                        phase=state["trial_plan"]["state"]
                        if phase=="run_complete":break
                        assert phase=="run_submitted",(name,phase,[p.read_text() for p in root.rglob("*.execution.json")])
                        time.sleep(.5)
                    else:raise AssertionError("no result within 120 seconds")
                    assert state["training_started"] is True
                    result=state["trial_plan"]["result"]
                    model=Path(result["model_folder"])/result["model_file"]
                    assert model.is_file() and hashlib.sha256(model.read_bytes()).hexdigest()==result["model_sha256"]
                    assert result["review_records"]==expected[-1]
                    assert len(list(root.rglob("*.joblib")))==1
                    # A fresh server reads the verified result, not a new run.
                    desk.close();desk=LocalDesk(python,root)
                    assert desk.request("GET","/api/desk")["trial_plan"]==state["trial_plan"]
                    desk.request("POST","/api/trial-run",submit,status=409)
                    # Verify actual modified file cannot masquerade as success.
                    original=model.read_bytes();model.write_bytes(original+b"X")
                    assert desk.request("GET","/api/desk")["trial_plan"]["state"]=="plan_needs_review"
                    model.write_bytes(original)
                    assert desk.request("GET","/api/desk")["trial_plan"]==state["trial_plan"]
                act("source-reset",source_revision=src)
                assert state["trial_plan"] is None and state["prepared_data"] is None
                desk.request("POST","/api/trial-plan",{"revision":rev,**args,"previous_plan":first["sha256"],**choices},status=409)
                assert len(list(root.rglob("plan.json")))==1
                assert len(list(root.rglob("*.joblib")))==int(train)
                if not train:assert not list(root.rglob("trial-*"))
                records.append(dict(source=name,kind=first["kind"],counts={k:first[k] for k in fields},
                                    choices=choices,source_csv_sha256=pin,reopened=True,
                                    old_plan_inactive=True,training_started=train,
                                    result=None if result is None else {k:v for k,v in result.items() if k!="model_folder"}))
            finally:desk.close()
    return {"python":subprocess.check_output([python,"-I","-c","import sys;print(sys.version.split()[0])"],text=True).strip(),"cases":records}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("raisin",type=Path);p.add_argument("energy",type=Path);p.add_argument("seoul",type=Path)
    p.add_argument("--python",default=sys.executable);p.add_argument("--train",action="store_true")
    a=p.parse_args()
    print(json.dumps(smoke(a.python,(a.raisin,a.energy,a.seoul),a.train),ensure_ascii=False,indent=2))
