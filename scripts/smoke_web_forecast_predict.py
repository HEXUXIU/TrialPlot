"""Installed local one-step forecast on pinned genuine Seoul bike observations."""
import argparse
import base64
import csv
import hashlib
import io
import json
from pathlib import Path
import sys
import tempfile
import time
import zipfile

from smoke_web_plan_routes import LocalDesk,predict

PIN="626385db0b8c1d1b6481f80f0dc98c872513416612733bfdfe2c4082c142a8ab"


def sha(b):return hashlib.sha256(b).hexdigest()


def smoke(python,source):
    raw=source.read_bytes();assert sha(raw)==PIN
    header,*records=list(csv.reader(io.StringIO(raw.decode("utf-8"))))
    assert header==["time_label","rented_bike_count"] and len(records)==8760
    audit=records[:-24];future=records[-24:];observed=dict(records)
    assert audit[-1][0]=="2018-11-29T23:00" and future[0][0]=="2018-11-30T00:00"
    stream=io.StringIO(newline="");csv.writer(stream).writerows([header,*audit]);raw=stream.getvalue().encode()
    with tempfile.TemporaryDirectory() as td:
        root=Path(td);desk=LocalDesk(python,root)
        try:
            state=desk.request("GET","/api/desk")
            def act(a,**kw):
                nonlocal state
                state=desk.request("POST","/api/"+a,{"revision":state["revision"],**kw});return state
            act("idea",goal="我想估计下一小时实际借车数量。")
            for field,value in [("answer_kind","forecast"),("input_kind","time-series"),("forecast_horizon","next"),("past_observations","available")]:
                act("answer",field=field,value=value)
            act("confirm")
            act("private-import",source_revision=None,private_revision=None,content_base64=base64.b64encode(raw).decode())
            act("private-roles",private_revision=state["private_source"]["private_revision"],roles={"time_label":"time","rented_bike_count":"answer"},
                inputs_confirmed=True,groups_confirmed=True)
            token=state["private_source"]["private_revision"]
            act("private-audit",private_revision=token,previous_audit=None,previous_plan=None,
                choices={"time_basis":"local-label","step_minutes":60,"validation_start":"2018-08-01T00:00",
                         "review_start":"2018-10-01T00:00","lag_steps":[1,24,168]})
            trial=state["private_source"]["trial"]
            act("private-plan",private_revision=token,audit_revision=trial["audit_revision"],previous_plan=None,choices={"use_all_eligible_history":True})
            trial=state["private_source"]["trial"]
            run={"revision":state["revision"],"private_revision":token,"audit_revision":trial["audit_revision"],
                 "plan_revision":trial["plan_revision"],"plan_sha256":trial["plan_sha256"]}
            desk.request("POST","/api/private-run",run)
            for _ in range(240):
                updated=desk.request("GET","/api/desk")
                ex=updated["private_source"]["trial"]["execution"]
                if ex["state"]!="run_submitted":break
                time.sleep(.25)
            assert ex["state"]=="run_complete",ex
            r=ex["result"];request={k:v for k,v in run.items() if k!="audit_revision"}
            packed=desk.request("POST","/api/model-download",request)
            bundle=root/"portable";bundle.mkdir()
            with zipfile.ZipFile(io.BytesIO(packed)) as z:
                for name in z.namelist():(bundle/name).write_bytes(z.read(name))
            args={**request,"model_sha256":r["model_sha256"]}
            def preview(at,status=200,**extra):
                return desk.request("POST","/api/private-forecast-preview",{**args,"at":at,**extra},status)
            def infer(payload,status=200):
                return desk.request("POST","/api/private-forecast-predict",payload,status)
            preview(audit[-1][0],409)
            preview("2018-11-30T00:30",409)
            preview(["2018-11-30T00:00","2018-11-30T01:00"],409)
            preview(None,409,temperature=1)
            initial=preview(None)["forecast_preview"]
            assert initial["at"]==future[0][0] and initial["observed_through"]==audit[-1][0]
            assert all(h["available_in_audited_table"] for h in initial["history"])
            assert all("value" not in h for h in initial["history"])
            # Measure multiple independent single-step forecasts; each uses only
            # the true earlier observations recorded in the historical dataset.
            receipts=[]
            cases=[]
            for i in (0,1,12,23):
                p=preview(future[i][0])["forecast_preview"]
                history_rows=[[h["time"],observed[h["time"]]] for h in p["history"] if h["required_by_model"]]
                file=bundle/("history-"+str(i)+".csv")
                with file.open("w",newline="",encoding="utf-8") as f:csv.writer(f).writerows([header,*history_rows])
                native=predict(python,bundle,["predict-forecast","--bundle",str(bundle),"--at",p["at"],"--history",str(file),"--trust-local-model"])
                payload={**args,"at":p["at"],"preview_sha256":p["preview_sha256"],"actual_observed":True,"same_units":True,
                         "observations":[{"time":h["time"],"value":observed[h["time"]]} for h in p["history"] if not h["available_in_audited_table"]]}
                cases.append((payload,native,p))
            def files():return {str(p.relative_to(root)):sha(p.read_bytes()) for p in root.rglob("*") if p.is_file() and not p.name.endswith(("-wal","-shm","-journal"))}
            before=files()
            for payload,native,p in cases:
                if payload["observations"]:
                    infer({**payload,"observations":[]},409)
                    infer({**payload,"observations":[{"time":p["at"],"value":"0"}]},409)
                infer({**payload,"actual_observed":False},409)
                infer({**payload,"same_units":False},409)
                infer({**payload,"preview_sha256":"0"*64},409)
                infer({**payload,"model_sha256":"0"*64},409)
                result=infer(payload)["forecast_prediction"]
                assert result["prediction"]==native["prediction"] and result["at"]==native["at"] and not result["retrained"]
                assert result==infer(payload)["forecast_prediction"]
                receipts.append({"at":result["at"],"native_prediction":result["prediction"],"missing_actuals_supplied":len(payload["observations"])})
            assert before==files() and desk.request("GET","/api/desk")==updated and desk.request("POST","/api/model-download",request)==packed
            desk.close();desk=LocalDesk(python,root)
            assert infer(cases[0][0])["forecast_prediction"]["prediction"]==cases[0][1]["prediction"]
            model=Path(r["model_folder"])/r["model_file"];original=model.read_bytes();model.write_bytes(original+b"changed")
            infer(cases[0][0],409);model.write_bytes(original)
            desk.request("POST","/api/idea",{"revision":state["revision"],"goal":"另一件事情"});infer(cases[0][0],409)
            return {"source_sha256":PIN,"audited_records":len(audit),"chronological_future_records_reserved":len(future),
                    "training":trial["plan"]["training"],"validation":trial["plan"]["validation"],"review":r["review_records"],
                    "heldout_review_mae":r["metrics"]["mae"],"forecasts":receipts,"four_native_predictions_exact":True,
                    "rolling_one_step_actuals_not_multistep":True,"new_actuals_not_persisted":True,"old_offgrid_missing_unconfirmed_tampered_refused":True,
                    "replay_and_restart_equal":True,"same_model_sha256":r["model_sha256"],"retrained":False}
        finally:desk.close()

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("source",type=Path);p.add_argument("--python",default=sys.executable);a=p.parse_args()
    print(json.dumps(smoke(a.python,a.source),indent=2,sort_keys=True))
