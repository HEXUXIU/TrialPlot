"""Actual public-source-derived owner CSV copies, not the public catalog flow.

Use actual pinned public data as reproducible examples of user-edited local
tables. The CSV names and notes are intentionally fictional and independent of
the public-source registry. No row parsing in the desk preview and no fit.
"""
import argparse
import base64
import csv
import hashlib
import io
import json
from pathlib import Path
import sqlite3
import subprocess
import sys
import tempfile

from agentic_automl.public_data import _convert,candidate
from smoke_desk_trial import CASES
from smoke_web_plan_routes import LocalDesk

NOTE="FICTIONAL_PRIVATE_VALUE_NOT_FOR_DISPLAY"


def fixture(source,case):
    name,target,goal,answer,inp,opts,_,pin=case
    raw=_convert(name,target,source.read_bytes())
    assert hashlib.sha256(raw).hexdigest()==pin
    cols,*records=list(csv.reader(io.StringIO(raw.decode("utf-8"),newline="")))
    newcols=[f"我的字段 {i+1}" for i in range(len(cols))]+["本机备注"]
    c=candidate(name,target)
    roles={}
    for old,new in zip(cols,newcols):
        roles[new]=("answer" if old==target else "group" if old==c.get("group_column") else
                    "time" if old==c.get("time_column") else "number")
    roles[newcols[-1]]="ignore"
    out=io.StringIO(newline="")
    w=csv.writer(out,lineterminator="\r\n")
    w.writerow(newcols);w.writerows([*r,NOTE] for r in records)
    return out.getvalue().encode("utf-8-sig"),newcols,roles,len(records)


def smoke(python,sources):
    receipts=[]
    for case,source in zip(CASES,sources):
        name,target,goal,answer,inp,opts,_,pin=case
        raw,cols,roles,n=fixture(source,case)
        with tempfile.TemporaryDirectory(prefix="trialplot-own-table-") as td:
            root=Path(td);desk=LocalDesk(python,root)
            try:
                state=desk.request("GET","/api/desk")
                def act(action,**kw):
                    nonlocal state
                    state=desk.request("POST","/api/"+action,{"revision":state["revision"],**kw})
                    assert not state["training_started"] and not state["training_permission"]
                    assert NOTE not in json.dumps(state,ensure_ascii=False)
                    return state
                act("idea",goal=goal)
                for field,value in [("answer_kind",answer),("input_kind",inp),
                    *[(k.removeprefix("--").replace("-","_"),v) for k,v in zip(opts[::2],opts[1::2])]]:
                    act("answer",field=field,value=value)
                act("confirm")
                assert state["current_source"] is None
                rev=state["revision"]
                act("private-import",source_revision=None,private_revision=None,content_base64=base64.b64encode(raw).decode())
                first=state["private_source"]
                assert first["columns"]==cols and first["roles"] is None
                assert first["csv_sha256"]==hashlib.sha256(raw).hexdigest() and first["bytes"]==len(raw)
                assert state["current_source"] is None
                with sqlite3.connect(root/"desk.sqlite") as db:
                    assert db.execute("SELECT snapshot FROM trialplot_private_csv_v1").fetchone()[0]==raw
                req={"revision":rev,"private_revision":first["private_revision"],"roles":roles,"inputs_confirmed":True,"groups_confirmed":True}
                desk.request("POST","/api/private-roles",{**req,"groups_confirmed":False},status=409)
                act("private-roles",**{k:v for k,v in req.items() if k!="revision"})
                second=state["private_source"]
                assert second["roles"]==roles and second["private_revision"]!=first["private_revision"]
                desk.request("POST","/api/private-roles",req,status=409)
                # No public preparation, draft, training or model output.
                assert state["prepared_data"] is None and state["trial_plan"] is None
                assert not list(root.rglob("*.joblib"))
            finally:desk.close()
            desk=LocalDesk(python,root)
            try:
                state=desk.request("GET","/api/desk")
                assert state["private_source"]==second and NOTE not in json.dumps(state)
                desk.request("POST","/api/source-select",{"revision":rev,"source_revision":None,"source":name,"target":target},status=409)
                act("source-select",source_revision=None,private_revision=second["private_revision"],source=name,target=target)
                assert state["private_source"] is None and state["current_source"]["review"]["question"]["field"]=="inputs"
                desk.request("POST","/api/private-roles",{**req,"private_revision":second["private_revision"]},status=409)
                with sqlite3.connect(root/"desk.sqlite") as db:
                    assert db.execute("SELECT snapshot,active FROM trialplot_private_csv_v1").fetchone()==(raw,0)
                receipts.append(dict(source=name,rows_in_fixture=n,columns=cols,roles=roles,csv_sha256=first["csv_sha256"],
                    bytes=len(raw),exact_private_snapshot=True,role_explicit=True,restored_on_restart=True,
                    stale_private_refused=True,row_values_not_returned=True,training_started=False))
            finally:desk.close()
    return dict(python=subprocess.check_output([python,"-I","-c","import sys;print(sys.version.split()[0])"],text=True).strip(),cases=receipts)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for v in ("raisin","energy","seoul"):p.add_argument(v,type=Path)
    p.add_argument("--python",default=sys.executable)
    a=p.parse_args();print(json.dumps(smoke(a.python,(a.raisin,a.energy,a.seoul)),indent=2,ensure_ascii=False))
