"""Installed local desk: explicit native fit, verified ZIP and prediction,, real pinned UCI Sentiment Labelled Sentences."""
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
from smoke_web_plan_routes import LocalDesk, predict

ARCHIVE="afc26626d710899948693e1a61405dce197f57ffa719fa1130d346b4cc095343"
SOURCES={"amazon_cells":"47003fc0a0d4840b00e96e715b6189bad09e7443a3da41c4cbe12ffc79f86ae3",
         "imdb":"aef2e49e3da25714d61175e3a6e68eeef74a20a2f914318dc3be9947ea86512d",
         "yelp":"c76468b7b5c6e56a0804d728345c5f84aa2142ddb214420f61cc9cfd4c00d2ea"}
def sha(raw):return hashlib.sha256(raw).hexdigest()
def smoke(python,archive):
    assert sha(archive.read_bytes())==ARCHIVE
    out=io.StringIO(newline="");w=csv.writer(out,lineterminator="\n")
    cols=["文字记录","已有答案","收集来源","自己的备注"];w.writerow(cols)
    first=None
    with zipfile.ZipFile(archive) as z:
        for source,digest in SOURCES.items():
            raw=z.read(f"sentiment labelled sentences/{source}_labelled.txt")
            assert sha(raw)==digest
            rows=raw.decode("utf-8").split("\n")
            if rows[-1]=="":rows.pop()
            assert len(rows)==1000
            for line in rows:
                t,sep,y=line.rpartition("\t");assert sep and y.strip() in ("0","1")
                if first is None:first=t
                w.writerow([t,"PRIVATE_ANSWER_"+y.strip(),source,"PRIVATE_NOTE"])
    raw=out.getvalue().encode("utf-8")
    with tempfile.TemporaryDirectory() as td:
        root=Path(td);desk=LocalDesk(python,root)
        try:
            state=desk.request("GET","/api/desk")
            def act(action,**kw):
                nonlocal state
                state=desk.request("POST","/api/"+action,{"revision":state["revision"],**kw})
                visible=json.dumps(state,ensure_ascii=False)
                assert all(v not in visible for v in (first,"PRIVATE_ANSWER_","PRIVATE_NOTE","amazon_cells","yelp"))
                assert not state["training_started"] and not state["training_permission"]
                return state
            act("idea",goal="我想把评论分成满意与不满意")
            act("answer",field="answer_kind",value="category");act("answer",field="input_kind",value="text");act("confirm")
            assert state["state"]=="sample_review_needed" and state["source_choices"]==[]
            act("private-import",source_revision=None,private_revision=None,content_base64=base64.b64encode(raw).decode())
            assert state["private_source"]["columns"]==cols
            act("private-roles",private_revision=state["private_source"]["private_revision"],
                roles=dict(zip(cols,["text","answer","source","ignore"])),inputs_confirmed=True,groups_confirmed=True)
            token=state["private_source"]["private_revision"]
            options=dict(private_revision=token,previous_audit=None,previous_plan=None,choices=dict(text_policy="verbatim",review_source="imdb"))
            act("private-audit",**options)
            trial=state["private_source"]["trial"];a=trial["audit"]
            data=root/"direct.csv";data.write_bytes(raw)
            native=predict(python,root,["check-text-data","--csv",str(data),"--text-column",cols[0],"--target",cols[1],"--source-column",cols[2],"--review-source","imdb","--text-policy","verbatim"])
            for k in ("exact_text","normalized_text","source_count","source_partitions","known_answers","blank_answers","smallest_category_records"):assert a[k]==native[k],k
            assert a["rows"]==native["records"]==3000 and a["classes"]==native["answer_categories"]==2
            assert a["exact_text"]["distinct_texts"]==2983 and a["normalized_text"]["distinct_texts"]==2979
            assert a["normalized_text"]["groups_overlapping_reserved_source"]==1
            desk.request("POST","/api/private-plan",dict(revision=state["revision"],private_revision=token,audit_revision=trial["audit_revision"],previous_plan=None,choices={"budget":20}),status=409)
            choices=dict(training_per_category=240,validation_per_category=80,review_per_category=None,
                one_per_normalized_group=True,exclude_cross_source_repeats=True)
            request=dict(private_revision=token,audit_revision=trial["audit_revision"],previous_plan=None)
            desk.request("POST","/api/private-plan",dict(revision=state["revision"],**request,choices={**choices,"exclude_cross_source_repeats":False}),status=409)
            act("private-plan",**request,choices=choices)
            plan=state["private_source"]["trial"];native_draft=plan["plan"]["native"]
            audit_file=root/"audit.json";audit_file.write_text(json.dumps(native,ensure_ascii=False))
            direct=predict(python,root,["draft-text","--csv",str(data),"--audit",str(audit_file),"--validation-per-category","80",
                "--one-per-normalized-group","--exclude-cross-source-repeats"])
            assert direct==native_draft
            assert (plan["plan"]["training"],plan["plan"]["validation"],plan["plan"]["review"])==(480,160,996)
            run_req=dict(revision=state["revision"],private_revision=token,audit_revision=plan["audit_revision"],plan_revision=plan["plan_revision"],plan_sha256=plan["plan_sha256"])
            export_req={k:v for k,v in run_req.items() if k!="audit_revision"}
            desk.request("POST","/api/private-run",{**run_req,"plan_sha256":"0"*64},status=409)
            desk.request("POST","/api/model-download",export_req,status=409)
            desk.request("POST","/api/private-plan",dict(revision=state["revision"],**request,choices=choices),status=409)
            desk.request("POST","/api/private-audit",dict(revision=state["revision"],**options),status=409)
            assert desk.request("GET","/api/desk")["private_source"]["trial"]==plan
            desk.close();desk=LocalDesk(python,root)
            assert desk.request("GET","/api/desk")["private_source"]["trial"]==plan
            assert not list(root.rglob("*.joblib"))
            desk.request("POST","/api/private-run",run_req)
            desk.request("POST","/api/private-run",run_req,status=409)
            for _ in range(240):
                updated=desk.request("GET","/api/desk")
                result=updated["private_source"]["trial"]["execution"]
                if result["state"]!="run_submitted":break
                time.sleep(.25)
            assert result["state"]=="run_complete",result
            result=result["result"];visible=json.dumps(updated,ensure_ascii=False)
            assert all(v not in visible for v in (first,"PRIVATE_ANSWER_","PRIVATE_NOTE"))
            model=Path(result["model_folder"]);report=json.loads((model/"report.json").read_bytes())
            assert report["draft"]==direct
            assert (report["training_records"],report["validation_records"],report["review_records"])==(480,160,996)
            body=desk.request("POST","/api/model-download",export_req)
            assert body==desk.request("POST","/api/model-download",export_req)
            deliver=root/"delivered";deliver.mkdir()
            with zipfile.ZipFile(io.BytesIO(body)) as z:
                names=sorted(z.namelist())
                assert names==["README.md","input-template.csv","text-manifest.json","text-model.joblib"]
                assert sha(z.read("text-model.joblib"))==result["model_sha256"]
                assert z.read("input-template.csv").decode()==cols[0]+"\n"
                assert "PRIVATE_NOTE" not in z.read("README.md").decode()
                for name in names:(deliver/name).write_bytes(z.read(name))
            fresh=deliver/"input-template.csv"
            fresh.write_text(cols[0]+"\nExcellent experience and a lovely surprise.\nA deeply disappointing experience.\n")
            def prediction(bundle):return predict(python,deliver,["predict-text","--csv",str(fresh),"--bundle",str(bundle),"--trust-local-model"])
            assert prediction(deliver)==prediction(model)
            desk.close();desk=LocalDesk(python,root)
            assert desk.request("POST","/api/model-download",export_req)==body
            m=model/result["model_file"];m.write_bytes(m.read_bytes()+b"changed")
            desk.request("POST","/api/model-download",export_req,status=409)
            return dict(source_archive_sha256=ARCHIVE,csv_sha256=sha(raw),rows=a["rows"],known_answers=a["known_answers"],
               exact_text=a["exact_text"],normalized_text=a["normalized_text"],source_partitions=a["source_partitions"],
               partitions=native_draft["partitions"],partition_sha256=native_draft["partition_sha256"],
               excluded_cross_source=native_draft["excluded_cross_source_records"],excluded_repeated=native_draft["excluded_repeat_records"],
               training_proposed=plan["plan"]["training"],direct_native_draft_equal=True,no_automatic_training=True,
               held_out=result["metrics"],recipe=report["selected_recipe"],model_bytes=result["model_bytes"],model_sha256=result["model_sha256"],
               zip_bytes=len(body),zip_members=names,portable_predictions_equal=True,
               stale_duplicate_and_tampered_download_refused=True,restart_equal=True)
        finally:desk.close()
if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("--python",default=sys.executable);parser.add_argument("archive",type=Path);a=parser.parse_args()
    print(json.dumps(smoke(a.python,a.archive),ensure_ascii=False,sort_keys=True,indent=2))
