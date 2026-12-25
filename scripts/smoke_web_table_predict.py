"""Actual local private classifier/regressor inference on pinned UCI samples."""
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
import numpy as np
from smoke_web_plan_routes import LocalDesk,predict


def sha(b):return hashlib.sha256(b).hexdigest()


def fixture(path,kind):
    raw=path.read_bytes()
    expected={"table-classification":"175ecbc52d351e0e0d9aa00605de09425b3a4826c5db294fabcbc24bcba955ab",
              "numeric-prediction":"db44dbe453acd464b5cf65be2fb01a28aa9c5b2630300e65fbe28cde35f5d96f"}[kind]
    assert sha(raw)==expected
    cols,*rows=list(csv.reader(io.StringIO(raw.decode("utf-8"))))
    if kind=="table-classification":
        # A deterministic categorical representation derived from the measured
        # Area, clearly not an additional independent observation.
        cols=cols[:-1]+["Area band",cols[-1]]
        rows=[r[:-1]+["large" if float(r[0])>=70000 else "small",r[-1]] for r in rows]
        reserve={i for label in {r[-1] for r in rows}
                 for i in [j for j,r in enumerate(rows) if r[-1]==label][-12:]}
        roles={c:("answer" if c=="Class" else "category" if c=="Area band" else "number") for c in cols}
    else:
        reserve=set(range(0,len(rows),32))
        roles={c:("answer" if c=="Y1" else "ignore" if c=="Y2" else "number") for c in cols}
    feature=[i for i,c in enumerate(cols) if roles[c] in ("number","category")]
    target=next(i for i,c in enumerate(cols) if roles[c]=="answer")
    audited=[r for i,r in enumerate(rows) if i not in reserve]
    fresh=[r for i,r in enumerate(rows) if i in reserve]
    def key(r):return tuple(r[j] if roles[cols[j]]=="category" else float(r[j]) for j in feature)
    assert not {key(r) for r in audited}.intersection(key(r) for r in fresh)
    assert len({key(r) for r in rows})==len(rows)
    return expected,cols,roles,feature,target,audited,fresh


def smoke(python,path,kind):
    digest,cols,roles,ix,target,audited,fresh=fixture(path,kind)
    fields=[cols[j] for j in ix];rows=[[r[j] for j in ix] for r in fresh]
    buf=io.StringIO(newline="");csv.writer(buf).writerows([cols,*audited]);raw=buf.getvalue().encode()
    classification=kind=="table-classification"
    with tempfile.TemporaryDirectory() as td:
        root=Path(td);desk=LocalDesk(python,root)
        try:
            state=desk.request("GET","/api/desk")
            def act(a,**kw):
                nonlocal state
                state=desk.request("POST","/api/"+a,{"revision":state["revision"],**kw})
                return state
            act("idea",goal="判断葡萄干品种" if classification else "预测建筑热负荷")
            act("answer",field="answer_kind",value="category" if classification else "number")
            act("answer",field="input_kind",value="table")
            if not classification:act("answer",field="numeric_answers",value="recorded")
            condition_note="自己的实际使用条件，先留到最后检查"
            target_condition="90" if classification else "2"
            act("success-conditions",previous_token=None,note=condition_note,target=target_condition)
            condition=state["success_conditions"]
            assert state["success_comparison"] is None and condition["target"]==target_condition
            act("confirm")
            act("private-import",source_revision=None,private_revision=None,content_base64=base64.b64encode(raw).decode())
            desk.request("POST","/api/success-conditions",{"revision":state["revision"],"previous_token":condition["token"],"note":"事后修改","target":"0"},409)
            assert state["success_conditions"]==condition
            act("private-roles",private_revision=state["private_source"]["private_revision"],roles=roles,inputs_confirmed=True,groups_confirmed=True)
            token=state["private_source"]["private_revision"]
            act("private-audit",private_revision=token,previous_audit=None,previous_plan=None,choices={})
            trial=state["private_source"]["trial"];choices={"budget":80}
            if trial["audit"].get("warnings"):choices["warnings_reviewed"]=True
            act("private-plan",private_revision=token,audit_revision=trial["audit_revision"],previous_plan=None,choices=choices)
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
            compared=updated["success_comparison"]
            assert updated["success_conditions"]==condition
            assert compared["state"]==("met" if (r["metrics"]["balanced_accuracy"]*100>=90 if classification else r["metrics"]["mae"]<=2) else "not_met")
            packed=desk.request("POST","/api/model-download",request)
            bundle=root/"portable";bundle.mkdir()
            with zipfile.ZipFile(io.BytesIO(packed)) as z:
                for name in z.namelist():
                    assert condition_note.encode() not in z.read(name)
                    (bundle/name).write_bytes(z.read(name))
            def native(values,name):
                new=bundle/(name+".csv")
                with new.open("w",newline="") as f:csv.writer(f).writerows([fields,*values])
                args=["predict","--model",str(bundle/"model.joblib")] if classification else ["predict-numeric","--bundle",str(bundle)]
                return predict(python,bundle,[*args,"--csv",str(new),"--trust-local-model"])["predictions"]
            expected=native(rows,"fresh")
            model=Path(r["model_folder"])/r["model_file"]
            with np.load(model.parent/"split.npz",allow_pickle=False) as z:
                review=z["test" if classification else "review"]
                indexes=z["canonical_to_csv_record"][review] if classification and "canonical_to_csv_record" in z else review
            assert len(indexes)==r["review_records"]
            # Native classification mapping uses source data-record indices.
            check_rows=[audited[int(i)] for i in indexes]
            check=native([[a[j] for j in ix] for a in check_rows],"review")
            if classification:
                metric=float(np.mean([v==a[target] for v,a in zip(check,check_rows)]))
                assert abs(metric-r["metrics"]["accuracy"])<1e-12,(metric,r["metrics"])
                categories={a[target] for a in check_rows}
                balanced=float(np.mean([np.mean([v==a[target] for v,a in zip(check,check_rows) if a[target]==c]) for c in categories]))
                assert abs(balanced-r["metrics"]["balanced_accuracy"])<1e-12
                assert compared["state"]==("met" if balanced*100>=90 else "not_met")
            else:
                metric=float(np.mean([abs(v-float(a[target])) for v,a in zip(check,check_rows)]))
                assert abs(metric-r["metrics"]["mae"])<1e-10,(metric,r["metrics"])
                assert compared["state"]==("met" if metric<=2 else "not_met")
            payload={**request,"model_sha256":r["model_sha256"],"columns":fields,"rows":rows,"same_units":True}
            def infer(data,status=200):return desk.request("POST","/api/private-table-predict",data,status)
            def files():return {str(p.relative_to(root)):sha(p.read_bytes()) for p in root.rglob("*") if p.is_file() and not p.name.endswith(("-wal","-shm","-journal"))}
            before=files()
            for bad in ({"same_units":False},{"columns":fields[::-1]},{"model_sha256":"0"*64},{"plan_sha256":"0"*64},
                        {"rows":[rows[0],rows[0]]},{"rows":[[audited[0][j] for j in ix]]},
                        {"rows":[["NaN",*rows[0][1:]]]},{"rows":[rows[0][:-1]]}):
                infer({**payload,**bad},409)
            result=infer(payload)["table_prediction"]
            assert result["predictions"]==[{"record":i+1,"answer":v} for i,v in enumerate(expected)]
            assert result["retrained"] is False and result["model_sha256"]==r["model_sha256"]
            assert result==infer(payload)["table_prediction"]
            assert desk.request("POST","/api/model-download",request)==packed and desk.request("GET","/api/desk")==updated
            assert before==files()
            if classification:
                altered=rows[0][:-1]+["unseen-category"]
                special=infer({**payload,"rows":[altered]})["table_prediction"]
                assert special["predictions"][0]["answer"]==native([altered],"unseen")[0]
                assert special["category_check"]["unseen"]==[{"column":"Area band","records":[1]}]
            desk.close();desk=LocalDesk(python,root)
            assert result==infer(payload)["table_prediction"]
            content=model.read_bytes();model.write_bytes(content+b"changed");infer(payload,409);model.write_bytes(content)
            changed=desk.request("POST","/api/idea",{"revision":state["revision"],"goal":"别的研究"});infer(payload,409)
            assert changed["success_conditions"] is None and changed["success_comparison"] is None
            return {"kind":kind,"source_sha256":digest,"audited_records":len(audited),"held_out_records":len(indexes),
                    "owner_pretrial_condition_verified_against_native_review":compared,"condition_not_exported_or_editable_after_selection":True,"native_held_out_metric_reproduced":True,"native_held_out_metric":metric,"new_same_corpus_measurements":len(rows),
                    "normalized_duplicate_free":True,"http_native_exact_match":True,"no_existing_file_changes":True,"restart_equal":True,
                    "wrong_units_schema_type_duplicate_stale_tamper_refused":True,"unseen_category_warning":classification,
                    "model_sha256":r["model_sha256"],"retrained":False}
        finally:desk.close()

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("raisin",type=Path);p.add_argument("energy",type=Path);p.add_argument("--python",default=sys.executable);a=p.parse_args()
    print(json.dumps([smoke(a.python,a.raisin,"table-classification"),smoke(a.python,a.energy,"numeric-prediction")],ensure_ascii=False,indent=2))
