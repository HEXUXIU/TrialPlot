"""Installed desk native worksheet replay on withheld labels from UCI Energy.

This reconstructs known benchmark simulation answers; not newly measured data.
"""
import argparse
import base64
import csv
import hashlib
import io
import json
from pathlib import Path
import sys
import tempfile
from zipfile import ZipFile

from smoke_web_plan_routes import LocalDesk,predict

def b(raw):return base64.b64encode(raw).decode()
def sha(raw):return hashlib.sha256(raw).hexdigest()
def sheet(rows):
    f=io.StringIO(newline="");csv.writer(f,lineterminator="\r\n").writerows(rows);return f.getvalue().encode()

def smoke(python,source):
    data=source.read_bytes()
    assert sha(data)=="db44dbe453acd464b5cf65be2fb01a28aa9c5b2630300e65fbe28cde35f5d96f"
    names,*rows=csv.reader(io.StringIO(data.decode("utf-8-sig")))
    columns=[*names,"shape_group"];features=names[:8]
    raw=sheet([columns,*[[*r[:8],"",r[9],"shape-"+",".join(r[:5])] for r in rows]])
    labels={i+1:r[8] for i,r in enumerate(rows)}
    roles={n:"number" for n in features};roles.update(Y1="answer",Y2="ignore",shape_group="group")
    choices={"roles":roles,"fit":32,"validation":8,"review":8,"acquisition":"representative","inputs_confirmed":True,"groups_confirmed":True}
    with tempfile.TemporaryDirectory() as td:
        root=Path(td);candidate=root/"candidate.csv";candidate.write_bytes(raw)
        desk=LocalDesk(python,root)
        try:
            state=desk.request("GET","/api/desk")
            def act(action,**kw):
                nonlocal state
                state=desk.request("POST","/api/"+action,{"revision":state["revision"],**kw})
            act("idea",goal="预测建筑采暖负荷，由实际试验记录答案")
            for f,v in [("answer_kind","number"),("input_kind","table"),("numeric_answers","blank")]:act("answer",field=f,value=v)
            rev=state["revision"];req={"revision":rev,"content_base64":b(raw)}
            desk.request("POST","/api/measurement-header",req,409)
            act("confirm");before=desk.request("GET","/api/desk")
            snapshot=(root/"desk.sqlite").read_bytes()
            h=desk.request("POST","/api/measurement-header",req)["measurement_header"]
            assert h["columns"]==columns and h["candidate_sha256"]==sha(raw)
            p={**req,"candidate_sha256":sha(raw),"choices":choices}
            plan=desk.request("POST","/api/measurement-plan",p)["measurement_plan"]
            desk.request("POST","/api/measurement-export",{**p,"plan_sha256":"0"*64},409)
            archive=desk.request("POST","/api/measurement-export",{**p,"plan_sha256":plan["plan_sha256"]})["measurement_export"]
            packed=base64.b64decode(archive["archive_base64"])
            assert archive["archive_sha256"]==sha(packed)
            with ZipFile(io.BytesIO(packed)) as z:
                planned=json.loads(z.read("plan.json"));blank=z.read("measurements.csv")
                assert sha(blank)==archive["worksheet_sha256"]
                assert b"shape-" not in blank and b"Y2" not in blank
            native=predict(python,root,["plan-numeric-measurements","--csv","candidate.csv","--target","Y1",
              *[v for c in features for v in ("--feature-column",c)],"--group-column","shape_group","--seed","17",
              "--fit-answers","32","--validation-answers","8","--review-answers","8","--acquisition","representative"])
            assert native==planned
            work=list(csv.reader(io.StringIO(blank.decode())))
            assert len(work)==49 and all(r[-1]=="" for r in work[1:])
            groups=[{tuple(rows[r["data_record"]-1][:5]) for r in native["partitions"][k]["record_locations"]} for k in ("fit","validation","review")]
            assert not (groups[0]&groups[1] or groups[0]&groups[2] or groups[1]&groups[2])
            # Browser restart and explicit current idea re-confirm, not a stored consent.
            desk.close();desk=LocalDesk(python,root)
            assert desk.request("GET","/api/desk")==before
            desk.request("POST","/api/confirm",{"revision":rev})
            partial=sheet([work[0],*[[*r[:-1],labels[int(r[0])] if i<7 else ""] for i,r in enumerate(work[1:])]])
            complete=sheet([work[0],*[[*r[:-1],labels[int(r[0])]] for r in work[1:]]])
            check={**req,"archive_base64":b(packed),"sheet_base64":b(partial),"actual_measurements":True}
            desk.request("POST","/api/measurement-check",{**check,"actual_measurements":False},409)
            a=desk.request("POST","/api/measurement-check",check)["measurement_check"]
            c=desk.request("POST","/api/measurement-check",{**check,"sheet_base64":b(complete)})["measurement_check"]
            assert a["total_recorded_answers"]==7 and c["total_recorded_answers"]==48
            assert c["total_missing_answers"]==0 and c["training_started"] is False
            changed=[list(r) for r in work];changed[1][1]="999999"
            desk.request("POST","/api/measurement-check",{**check,"sheet_base64":b(sheet(changed))},409)
            assert desk.request("GET","/api/desk")==before
            assert (root/"desk.sqlite").read_bytes()==snapshot and not list(root.rglob("*.joblib"))
            def training(verified,filled):
                return {**check,"sheet_base64":b(filled),**{k:verified[k] for k in ("check_token","check_sha256","plan_sha256","answered_csv_sha256")},"confirmed_training":True}
            desk.request("POST","/api/measurement-run",training(a,partial),409)
            run=training(c,complete)
            for bad in ({"confirmed_training":False},{"check_token":"0"*64},{"answered_csv_sha256":"0"*64},{"sheet_base64":b(partial)}):
                desk.request("POST","/api/measurement-run",{**run,**bad},409)
            fitted=desk.request("POST","/api/measurement-run",run)["measurement_run"]
            assert (fitted["training_labels"],fitted["validation_labels"],fitted["review_labels"])==(32,8,8)
            desk.request("POST","/api/measurement-run",run,409)
            download={"revision":rev,"measurement_check_sha256":fitted["check_sha256"],"bundle_sha256":fitted["bundle_sha256"]}
            model_zip=desk.request("POST","/api/model-download",download)
            assert sha(model_zip)==fitted["bundle_sha256"]
            assert (root/"desk.sqlite").read_bytes()==snapshot and not list(root.rglob("*.joblib"))
            model=root/"portable";model.mkdir()
            with ZipFile(io.BytesIO(model_zip)) as z:
                assert sorted(z.namelist())==["README.md","input-template.csv","numeric-manifest.json","numeric-model.joblib"]
                for n in z.namelist():(model/n).write_bytes(z.read(n))
            (root/"plan.json").write_bytes(json.dumps(planned,ensure_ascii=False,sort_keys=True,separators=(",",":")).encode()+b"\n")
            assert sha((root/"plan.json").read_bytes())==c["plan_sha256"]
            (root/"filled.csv").write_bytes(complete)
            restored=predict(python,root,["import-numeric-measurement-sheet","--candidate","candidate.csv","--plan","plan.json","--sheet","filled.csv","--confirmed-plan-sha256",c["plan_sha256"],"--output","native-copy"])
            assert restored["checked_answers"]["answered_csv_sha256"]==c["answered_csv_sha256"]
            native_fitted=predict(python,root,["run-numeric-measurements","--candidate","candidate.csv","--answered","native-copy/answered.csv","--plan","plan.json",
                "--confirmed-plan-sha256",c["plan_sha256"],"--confirmed-answered-sha256",c["answered_csv_sha256"],"--output","native-model"])
            assert all(fitted["review"][k]==native_fitted["review"][k] and fitted["median_reference_review"][k]==native_fitted["median_reference_review"][k] for k in ("mae","rmse"))
            used={r["data_record"] for k in ("fit","validation","review") for r in native["partitions"][k]["record_locations"]}
            fresh=[r[:8] for i,r in enumerate(rows,1) if i not in used][:24]
            (root/"fresh.csv").write_bytes(sheet([features,*fresh]))
            def guesses(bundle):
                return predict(python,root,["predict-numeric","--bundle",bundle,"--csv","fresh.csv","--trust-local-model"])["predictions"]
            assert guesses("portable")==guesses("native-model") and len(fresh)==24
            desk.request("POST","/api/idea",{"revision":rev,"goal":"完全不同的研究"})
            desk.request("POST","/api/measurement-check",check,409)
            desk.request("POST","/api/model-download",download,409)
            return {"source_sha256":sha(data),"candidate_records":len(rows),"selected_measurements":48,
                    "native_plan_equal":True,"disjoint_shape_groups":True,"partial_verified":7,"complete_verified":48,
                    "original_and_desk_unchanged_before_new_idea":True,"unconfirmed_changed_input_stale_refused":True,
                    "trained_roles":[fitted["training_labels"],fitted["validation_labels"],fitted["review_labels"]],
                    "reserved_review":fitted["review"],"median_reference_review":fitted["median_reference_review"],
                    "native_metric_and_24_new_predictions_equal":True,"model_sha256":fitted["model_sha256"],
                    "bundle_sha256":fitted["bundle_sha256"],"duplicate_fit_refused":True,"model_not_persisted":True,
                    "scope":"Existing public simulation answers withheld and restored for verification, not fresh physical measurements or general accuracy evidence."}
        finally:desk.close()

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("source",type=Path);p.add_argument("--python",default=sys.executable);a=p.parse_args()
    print(json.dumps(smoke(a.python,a.source),indent=2))
