"""Actual three pinned public sources through installed loopback desk endpoints.

No training or network to dataset hosts. Each proposal is rebuilt on restart.
"""
import argparse
import csv
import io
import zipfile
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
    def __init__(self, python, root,extra=()):
        self.proc = subprocess.Popen([python,"-I","-m","agentic_automl","desk","--state-file",str(root/"desk.sqlite"),*extra],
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
            if path=="/api/model-download" and status==200:
                assert response.getheader("Content-Type")=="application/zip"
                assert response.getheader("Content-Disposition")=='attachment; filename="trialplot-model.zip"'
                assert int(response.getheader("Content-Length"))==len(raw)
                return raw
            return raw if path=="/" else json.loads(raw)
        finally:conn.close()


def predict(python,root,args):
    p=subprocess.run([python,"-I","-m","agentic_automl",*args],cwd=root,capture_output=True,text=True,timeout=60)
    assert p.returncode==0,(args,p.stderr)
    return json.loads(p.stdout)


def handoff(python,body,model,result,source_csv,kind,private=False):
    with tempfile.TemporaryDirectory(prefix="trialplot-portable-model-") as temporary:
        out=Path(temporary)
        with zipfile.ZipFile(io.BytesIO(body)) as z:
            template="history-template.csv" if kind=="rolling-forecast" else "input-template.csv"
            expected={result["model_file"],result["manifest_file"],"README.md",template}
            assert set(z.namelist())==expected and len(z.namelist())==len(expected)
            assert z.testzip() is None
            assert z.read(result["model_file"])==model.read_bytes()
            assert z.read(result["manifest_file"])==(model.parent/result["manifest_file"]).read_bytes()
            for name in sorted(expected):(out/name).write_bytes(z.read(name))
        guide=(out/"README.md").read_text()
        if private:
            assert "自己选择的本地表格" in guide and "CC BY 4.0" not in guide
        else:assert "CC BY 4.0" in guide
        with source_csv.open(newline="",encoding="utf-8-sig") as f:src=list(csv.DictReader(f))
        with (out/template).open(newline="") as f:rows=list(csv.reader(f))
        cols=rows[0]
        if kind=="rolling-forecast":
            # Template contains timestamps but no recorded answers; fill the
            # user's earlier observations only. No original source handed off.
            recorded={r[cols[0]]:r[cols[1]] for r in src}
            filled=[[r[0],recorded[r[0]]] for r in rows[1:]]
            guide=(out/"README.md").read_text()
            at=guide.split("--at ",1)[1].split()[0]
            args=["predict-forecast","--bundle",".","--at",at,"--history",template,"--trust-local-model"]
            ref=["predict-forecast","--bundle",str(model.parent),"--at",at,"--history",template,"--trust-local-model"]
        else:
            assert len(rows)==1
            filled=[[r[c] for c in cols] for r in src[:3]]
            if kind=="numeric-prediction":
                args=["predict-numeric","--bundle",".","--csv",template,"--trust-local-model"]
                ref=["predict-numeric","--bundle",str(model.parent),"--csv",template,"--trust-local-model"]
            else:
                args=["predict","--model",result["model_file"],"--csv",template,"--trust-local-model"]
                ref=["predict","--model",str(model),"--csv",template,"--trust-local-model"]
        with (out/template).open("w",newline="") as f:csv.writer(f,lineterminator="\n").writerows([cols,*filled])
        assert predict(python,out,args)==predict(python,out,ref)
        return dict(portable_predictions_equal=True,downloaded_files=sorted(expected),zip_bytes=len(body))


def smoke(python,sources,train=False,download=False):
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
                result=None;portable=None
                if train:
                    submit={"revision":rev,"source_revision":src,"plan_sha256":first["sha256"]}
                    desk.request("POST","/api/trial-run",{**submit,"plan_sha256":"0"*64},status=409)
                    if download:desk.request("POST","/api/model-download",submit,status=409)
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
                    if download:
                        desk.request("POST","/api/model-download",{**submit,"plan_sha256":"0"*64},status=409)
                        desk.request("POST","/api/model-download",{**submit,"path":str(model)},status=409)
                        body=desk.request("POST","/api/model-download",submit)
                        data=next(root.rglob("data/data.csv"))
                        portable=handoff(python,body,model,result,data,first["kind"])
                        assert desk.request("POST","/api/model-download",submit)==body
                    # Verify actual modified file cannot masquerade as success.
                    original=model.read_bytes();model.write_bytes(original+b"X")
                    assert desk.request("GET","/api/desk")["trial_plan"]["state"]=="plan_needs_review"
                    if download:desk.request("POST","/api/model-download",submit,status=409)
                    model.write_bytes(original)
                    assert desk.request("GET","/api/desk")["trial_plan"]==state["trial_plan"]
                act("source-reset",source_revision=src)
                assert state["trial_plan"] is None and state["prepared_data"] is None
                if download:desk.request("POST","/api/model-download",submit,status=409)
                desk.request("POST","/api/trial-plan",{"revision":rev,**args,"previous_plan":first["sha256"],**choices},status=409)
                assert len(list(root.rglob("plan.json")))==1
                assert len(list(root.rglob("*.joblib")))==int(train)
                if not train:assert not list(root.rglob("trial-*"))
                records.append(dict(source=name,kind=first["kind"],counts={k:first[k] for k in fields},
                                    choices=choices,source_csv_sha256=pin,reopened=True,
                                    old_plan_inactive=True,training_started=train,
                                    result=None if result is None else {k:v for k,v in result.items() if k!="model_folder"},portable=portable))
            finally:desk.close()
    return {"python":subprocess.check_output([python,"-I","-c","import sys;print(sys.version.split()[0])"],text=True).strip(),"cases":records}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("raisin",type=Path);p.add_argument("energy",type=Path);p.add_argument("seoul",type=Path)
    p.add_argument("--python",default=sys.executable);p.add_argument("--train",action="store_true");p.add_argument("--download",action="store_true")
    a=p.parse_args()
    print(json.dumps(smoke(a.python,(a.raisin,a.energy,a.seoul),a.train or a.download,a.download),ensure_ascii=False,indent=2))
