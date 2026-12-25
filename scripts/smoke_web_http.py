"""Installed local HTTP flow, distinct from the full Chromium UI smoke."""
import argparse
import hashlib
from http.client import HTTPConnection
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile


def smoke(python):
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
            state=json.loads(req("GET","/api/desk"));states=[state["state"]]
            assert state["state"]=="empty_desk" and not db.exists()
            goal="我想知道哪些纸片适合染色。"
            def act(action,**choices):
                nonlocal state
                state=json.loads(req("POST","/api/"+action,json.dumps({"revision":state["revision"],**choices})))
                assert not state["training_permission"] and not state["training_started"]
                assert state["idea"]["goal"]==goal
                states.append(state["state"])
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
            assert list(root.iterdir())==[db]
            version=subprocess.check_output([python,"-I","-c","import sys; print(sys.version.split()[0])"],text=True).strip()
            return {"python":version,"states":states,"assets":assets,"stale_refused":True,
                    "only_state_file":True,"training_started":False}
        finally:
            proc.terminate()
            try:proc.wait(5)
            except subprocess.TimeoutExpired:proc.kill();proc.wait()


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--python",default=sys.executable)
    a=p.parse_args()
    print(json.dumps(smoke(a.python),ensure_ascii=False,sort_keys=True,indent=2))
