"""Actual public-source-derived owner CSV copies, not the public catalog flow.

Use actual pinned public data as reproducible examples of user-edited local
tables. The CSV names and notes are intentionally fictional and independent of
the public-source registry. Header preview does not parse rows; --train performs real native fits.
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
import time

from agentic_automl.public_data import _convert,candidate
from smoke_desk_trial import CASES
from smoke_web_plan_routes import LocalDesk,handoff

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


def smoke(python,sources,audit=False,train=False,download=False):
    train=train or download
    audit=audit or train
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
                checked=None
                if audit:
                    choices={} if answer!="forecast" else dict(time_basis="local-label",step_minutes=60,
                         validation_start="2018-08-01T00:00",review_start="2018-10-01T00:00",lag_steps=[1,24,168])
                    act("private-audit",private_revision=second["private_revision"],previous_audit=None,previous_plan=None,choices=choices)
                    check=state["private_source"]["trial"];a=check["audit"]
                    expect=(540,180,180) if answer=="category" else (512,128,128) if answer=="number" else (5664,1464,1464)
                    assert tuple(a[k] for k in ("training_pool","validation","review"))==expect
                    # Native checks replay independently from a separate owner-copy
                    # file, not from the desk's temporary audit path.
                    with tempfile.TemporaryDirectory(prefix="trialplot-direct-check-") as td2:
                        fp=Path(td2)/"other-copy.csv";fp.write_bytes(raw)
                        y=next(k for k,v in roles.items() if v=="answer")
                        group=next((k for k,v in roles.items() if v=="group"),None)
                        features=[k for k in cols if roles[k] in ("number","category")]
                        if answer=="category":
                            from agentic_automl.core import check_csv
                            direct=check_csv(fp,y,group_column=group,ignored_columns=[k for k,v in roles.items() if v=="ignore"],pin_snapshot=True)
                            pinned=direct["csv_split_sha256"]
                        elif answer=="number":
                            from agentic_automl.numeric_trial import check_numeric_target
                            direct=check_numeric_target(fp,y,features,group=group);pinned=direct["split_sha256"]
                        else:
                            from agentic_automl.forecast_check import check_forecast_data
                            direct=check_forecast_data(fp,next(k for k,v in roles.items() if v=="time"),y,**choices)
                            pinned=direct["eligible_partition_sha256"]
                    assert a["split_sha256"]==pinned
                    selection={"use_all_eligible_history":True} if answer=="forecast" else {"budget":80}
                    if a.get("warnings"):selection["warnings_reviewed"]=True
                    req_plan=dict(revision=rev,private_revision=second["private_revision"],audit_revision=check["audit_revision"],
                                  previous_plan=None,choices=selection)
                    act("private-plan",**{k:v for k,v in req_plan.items() if k!="revision"})
                    second=state["private_source"];plan=second["trial"]["plan"]
                    assert plan["training"]==(expect[0] if answer=="forecast" else 80)
                    desk.request("POST","/api/private-plan",req_plan,status=409)
                    checked=dict(counts=dict(zip(("training_pool","validation","review"),expect)),training_budget=plan["training"],
                                 split_sha256=pinned,native_split_equal=True)
                assert not list(root.rglob("*.joblib"))
                if train:
                    t=second["trial"]
                    run_req=dict(revision=rev,private_revision=second["private_revision"],audit_revision=t["audit_revision"],
                                 plan_revision=t["plan_revision"],plan_sha256=t["plan_sha256"])
                    export_req={k:v for k,v in run_req.items() if k!="audit_revision"}
                    if download:desk.request("POST","/api/model-download",export_req,status=409)
                    desk.request("POST","/api/private-run",{**run_req,"plan_sha256":"0"*64},status=409)
                    state=desk.request("POST","/api/private-run",run_req)
                    desk.request("POST","/api/private-run",run_req,status=409)
                    desk.request("POST","/api/private-plan",{**req_plan,"previous_plan":t["plan_revision"]},status=409)
                    for _ in range(180):
                        state=desk.request("GET","/api/desk")
                        e=state["private_source"]["trial"]["execution"]
                        if e["state"]!="run_submitted":break
                        time.sleep(.5)
                    assert e["state"]=="run_complete",e
                    assert state["training_started"] is True and NOTE not in json.dumps(state)
                    second=state["private_source"];result=e["result"];path=Path(result["model_folder"])/result["model_file"]
                    assert hashlib.sha256(path.read_bytes()).hexdigest()==result["model_sha256"]
                    checked["result"]=result["metrics"];checked["model_sha256"]=result["model_sha256"]
                    checked["model_bytes"]=result["model_bytes"]
                    if download:
                        desk.request("POST","/api/model-download",{**export_req,"plan_sha256":"0"*64},status=409)
                        desk.request("POST","/api/model-download",{**export_req,"folder":"/tmp"},status=409)
                        body=desk.request("POST","/api/model-download",export_req)
                        assert body==desk.request("POST","/api/model-download",export_req)
                        with tempfile.TemporaryDirectory(prefix="trialplot-private-prediction-") as td3:
                            source_csv=Path(td3)/"owner.csv";source_csv.write_bytes(raw)
                            checked["download"]=handoff(python,body,path,result,source_csv,second["kind"],private=True)
                        import zipfile
                        with zipfile.ZipFile(io.BytesIO(body)) as z:
                            assert all(NOTE.encode() not in z.read(name) for name in z.namelist())
                        original=path.read_bytes()
                        path.write_bytes(original+b"changed")
                        desk.request("POST","/api/model-download",export_req,status=409)
                        path.write_bytes(original)


            finally:desk.close()
            desk=LocalDesk(python,root)
            try:
                state=desk.request("GET","/api/desk")
                assert state["private_source"]==second and NOTE not in json.dumps(state)
                desk.request("POST","/api/source-select",{"revision":rev,"source_revision":None,"source":name,"target":target},status=409)
                act("source-select",source_revision=None,private_revision=second["private_revision"],source=name,target=target)
                assert state["private_source"] is None and state["current_source"]["review"]["question"]["field"]=="inputs"
                if download:desk.request("POST","/api/model-download",export_req,status=409)
                desk.request("POST","/api/private-roles",{**req,"private_revision":second["private_revision"]},status=409)
                with sqlite3.connect(root/"desk.sqlite") as db:
                    assert db.execute("SELECT snapshot,active FROM trialplot_private_csv_v1").fetchone()==(raw,0)
                receipts.append(dict(source=name,rows_in_fixture=n,columns=cols,roles=roles,csv_sha256=first["csv_sha256"],
                    bytes=len(raw),exact_private_snapshot=True,role_explicit=True,restored_on_restart=True,
                    stale_private_refused=True,row_values_not_returned=True,training_started=train,actual_native_check=checked))
            finally:desk.close()
    return dict(python=subprocess.check_output([python,"-I","-c","import sys;print(sys.version.split()[0])"],text=True).strip(),cases=receipts)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for v in ("raisin","energy","seoul"):p.add_argument(v,type=Path)
    p.add_argument("--python",default=sys.executable);p.add_argument("--audit",action="store_true")
    p.add_argument("--train",action="store_true");p.add_argument("--download",action="store_true");a=p.parse_args();print(json.dumps(smoke(a.python,(a.raisin,a.energy,a.seoul),a.audit,a.train,a.download),indent=2,ensure_ascii=False))
