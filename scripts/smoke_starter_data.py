"""Actual installed sample-free practice preparation. No network or training."""
import argparse
import base64
import hashlib
import json
from pathlib import Path
import sys
import tempfile
from smoke_web_plan_routes import LocalDesk

def smoke(python,archive):
    raw=archive.read_bytes()
    with tempfile.TemporaryDirectory() as td:
        root=Path(td);desk=LocalDesk(python,root)
        try:
            state=desk.request("GET","/api/desk")
            def act(action,**kw):
                nonlocal state
                state=desk.request("POST","/api/"+action,{"revision":state["revision"],**kw})
                return state
            assert state["starter_choices"]==[]
            # All five routes have reviewed practice choices. Only the new two
            # are prepared here; existing public table or forecast flow remains unchanged.
            all_routes={}
            for kind,inp,extra in (("category","table",[]),("number","table",[("numeric_answers","recorded")]),
                                    ("forecast","time-series",[("forecast_horizon","next"),("past_observations","available")])):
                act("idea",goal="示例资料选择")
                for f,v in [("answer_kind",kind),("input_kind",inp),*extra]:act("answer",field=f,value=v)
                act("confirm")
                assert state["source_choices"] and not state["starter_choices"]
                all_routes[kind+"-"+inp]=len(state["source_choices"])
            act("idea",goal="用英文评论学习文字分类")
            act("answer",field="answer_kind",value="category");act("answer",field="input_kind",value="text")
            req={"revision":state["revision"],"starter":"sentiment-practice","practice_only":True,"content_base64":base64.b64encode(raw).decode()}
            desk.request("POST","/api/starter-prepare",req,409)
            act("confirm");c=state["starter_choices"][0];assert c["license"]=="CC BY 4.0" and c["rows"]==3000
            assert c["source_sha256"]==hashlib.sha256(raw).hexdigest()
            all_routes["text-classification"]=len(state["starter_choices"])
            disk=desk.request("GET","/api/desk")
            desk.request("POST","/api/starter-prepare",{**req,"practice_only":False},409)
            desk.request("POST","/api/starter-prepare",{**req,"content_base64":base64.b64encode(raw[:-1]+b"x").decode()},409)
            r=desk.request("POST","/api/starter-prepare",req)["starter_prepared"]
            assert r["records"]==3000 and r["normalized_distinct"]==2979 and not r["training_started"]
            assert disk==desk.request("GET","/api/desk") and not (root/"desk.sqlite.trialplot").exists()
            act("private-import",source_revision=None,private_revision=None,content_base64=r["data_base64"])
            p=state["private_source"]
            assert p["csv_sha256"]==r["csv_sha256"] and p["columns"]==["文字","类别","来源","资料出处"]
            act("private-roles",private_revision=p["private_revision"],roles={"文字":"text","类别":"answer","来源":"source","资料出处":"ignore"},
                inputs_confirmed=True,groups_confirmed=True)
            act("private-audit",private_revision=state["private_source"]["private_revision"],previous_audit=None,previous_plan=None,
                choices={"text_policy":"verbatim","review_source":"imdb"})
            assert state["private_source"]["trial"]["audit"]["known_answers"]==3000
            old=req
            act("idea",goal="练习识别手写数字")
            desk.request("POST","/api/starter-prepare",old,409)
            act("answer",field="answer_kind",value="category");act("answer",field="input_kind",value="image");act("confirm")
            c=state["starter_choices"][0];all_routes["image-classification"]=len(state["starter_choices"])
            q={"revision":state["revision"],"starter":"digits-practice","practice_only":True}
            desk.request("POST","/api/starter-prepare",{**q,"practice_only":False},409)
            disk=desk.request("GET","/api/desk")
            image=desk.request("POST","/api/starter-prepare",q)["starter_prepared"]
            assert image["source_sha256"]==c["source_sha256"]
            assert desk.request("GET","/api/desk")==disk
            assert len(image["groups"])==2 and all(len(g)==20 for g in image["groups"])
            assert image["audit"]["exact_decoded_rgb"]["distinct"]==40
            audited=desk.request("POST","/api/private-image-check",{"revision":state["revision"],"groups":image["groups"]})["image_audit"]
            assert audited==image["audit"] and not audited["training_started"]
            assert not list(root.rglob("*.joblib"))
            return {"all_five_routes_have_reviewed_choices":all_routes,"text_source_sha256":r["source_sha256"],
                    "text_rows":r["records"],"text_normalized_distinct":r["normalized_distinct"],"text_explicit_import_and_native_audit":True,
                    "image_source_sha256":image["source_sha256"],"image_rows":40,"image_native_audit_equal":True,
                    "unconfirmed_wrong_archive_and_stale_refused":True,"preflight_does_not_persist_auto_train_or_download":True}
        finally:desk.close()

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("archive",type=Path);p.add_argument("--python",default=sys.executable);a=p.parse_args()
    print(json.dumps(smoke(a.python,a.archive),ensure_ascii=False,indent=2))
