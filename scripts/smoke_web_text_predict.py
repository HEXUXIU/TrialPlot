"""Installed loopback desk prediction against a pinned real UCI text subset."""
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

from smoke_web_private_text import ARCHIVE, SOURCES
from smoke_web_plan_routes import LocalDesk, predict
from agentic_automl.text_check import canonical_text


def sha(b):
    return hashlib.sha256(b).hexdigest()


def smoke(python, archive):
    assert sha(archive.read_bytes())==ARCHIVE
    corpus=[];new=[];seen=set()
    with zipfile.ZipFile(archive) as z:
        for source,digest in SOURCES.items():
            raw=z.read(f"sentiment labelled sentences/{source}_labelled.txt")
            assert sha(raw)==digest
            rows=[line.rpartition("\t") for line in raw.decode("utf-8").splitlines()]
            for label in ("0","1"):
                count=0
                target=40 if source=="imdb" else 60
                for text,sep,y in rows:
                    if y.strip()!=label or not sep:continue
                    key=canonical_text(text)
                    if key in seen:continue
                    seen.add(key)
                    answer="满意" if label=="1" else "不满意"
                    if count<target:corpus.append([text,answer,source])
                    else:new.append((text,answer))
                    count+=1
                    if count==target+5:break
                assert count==target+5
    assert len(corpus)==320 and len(new)==30 and len(seen)==350
    stream=io.StringIO(newline="")
    csv.writer(stream).writerows([["文字","类别","来源"],*corpus])
    with tempfile.TemporaryDirectory() as td:
        root=Path(td);desk=LocalDesk(python,root)
        try:
            state=desk.request("GET","/api/desk")
            def act(action,**kw):
                nonlocal state
                state=desk.request("POST","/api/"+action,{"revision":state["revision"],**kw})
                return state
            act("idea",goal="我想将真实评论分成两类。")
            act("answer",field="answer_kind",value="category");act("answer",field="input_kind",value="text");act("confirm")
            act("private-import",source_revision=None,private_revision=None,content_base64=base64.b64encode(stream.getvalue().encode()).decode())
            act("private-roles",private_revision=state["private_source"]["private_revision"],roles={"文字":"text","类别":"answer","来源":"source"},
                inputs_confirmed=True,groups_confirmed=True)
            token=state["private_source"]["private_revision"]
            act("private-audit",private_revision=token,previous_audit=None,previous_plan=None,
                choices={"text_policy":"verbatim","review_source":"imdb"})
            audit=state["private_source"]["trial"]["audit_revision"]
            act("private-plan",private_revision=token,audit_revision=audit,previous_plan=None,
                choices={"training_per_category":40,"validation_per_category":20,"review_per_category":None,
                         "one_per_normalized_group":True,"exclude_cross_source_repeats":True})
            plan=state["private_source"]["trial"]
            run={"revision":state["revision"],"private_revision":token,"audit_revision":audit,
                 "plan_revision":plan["plan_revision"],"plan_sha256":plan["plan_sha256"]}
            desk.request("POST","/api/private-run",run)
            for _ in range(240):
                updated=desk.request("GET","/api/desk")
                ex=updated["private_source"]["trial"]["execution"]
                if ex["state"]!="run_submitted":break
                time.sleep(.25)
            assert ex["state"]=="run_complete",ex
            r=ex["result"]
            assert r["review_records"]==80
            request={k:v for k,v in run.items() if k!="audit_revision"}
            packed=desk.request("POST","/api/model-download",request)
            bundle=root/"portable";bundle.mkdir()
            with zipfile.ZipFile(io.BytesIO(packed)) as z:
                assert sorted(z.namelist())==["README.md","input-template.csv","text-manifest.json","text-model.joblib"]
                for name in z.namelist():(bundle/name).write_bytes(z.read(name))
            fresh=bundle/"fresh.csv"
            with fresh.open("w",newline="",encoding="utf-8") as f:csv.writer(f).writerows([["文字"],*((t,) for t,_ in new)])
            native=predict(python,bundle,["predict-text","--csv",str(fresh),"--bundle",str(bundle),"--trust-local-model"])
            payload={**request,"model_sha256":r["model_sha256"],"texts":[t for t,_ in new]}
            def infer(data,status=200):
                return desk.request("POST","/api/private-text-predict",data,status)
            def files():return {str(p.relative_to(root)):sha(p.read_bytes()) for p in root.rglob("*") if p.is_file() and not p.name.endswith(("-wal","-shm","-journal"))}
            before=files()
            infer({**payload,"model_sha256":"0"*64},409)
            infer({**payload,"plan_sha256":"0"*64},409)
            infer({**payload,"texts":["  "+corpus[0][0].upper()+"  "]},409)
            infer({**payload,"texts":[new[0][0],new[0][0].upper()]},409)
            infer({**payload,"texts":[" "]},409)
            infer({**payload,"texts":["x"]*33},409)
            response=infer(payload)["text_prediction"]
            assert response["predictions"]==[{"record":i+1,"answer":v} for i,v in enumerate(native["predictions"])]
            assert response["retrained"] is False and response["records"]==30 and response["model_sha256"]==r["model_sha256"]
            assert response==infer(payload)["text_prediction"]
            assert all(t not in json.dumps(response,ensure_ascii=False) for t,_ in new)
            assert desk.request("GET","/api/desk")==updated
            assert desk.request("POST","/api/model-download",request)==packed
            assert before==files()
            desk.close();desk=LocalDesk(python,root)
            assert response==infer(payload)["text_prediction"]
            model=Path(r["model_folder"])/r["model_file"];original=model.read_bytes()
            model.write_bytes(original+b"changed")
            infer(payload,409)
            model.write_bytes(original)
            desk.request("POST","/api/idea",{"revision":state["revision"],"goal":"一个新研究方向"})
            infer(payload,409)
            return {"source_archive_sha256":ARCHIVE,"audited_rows":len(corpus),
                    "training":plan["plan"]["training"],"validation":plan["plan"]["validation"],"review":r["review_records"],
                    "new_genuine_uci_rows":len(new),"normalized_disjoint":True,
                    "http_native_exact_prediction_match":True,"native_predictions_correct_on_fixture":sum(v==answer for v,(_,answer) in zip(native["predictions"],new)),
                    "same_source_fixture_not_external_generalization":True,"replay_identical":True,"restart_identical":True,
                    "input_not_persisted":True,"existing_files_byte_equal":True,"old_duplicate_stale_tampered_and_blank_refused":True,
                    "model_sha256":r["model_sha256"],"retrained":False}
        finally:desk.close()

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("archive",type=Path);p.add_argument("--python",default=sys.executable);a=p.parse_args()
    print(json.dumps(smoke(a.python,a.archive),ensure_ascii=False,indent=2,sort_keys=True))
