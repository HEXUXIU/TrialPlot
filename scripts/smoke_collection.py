"""Real installed collection template and native audit using pinned Raisin records."""
import argparse
import base64
import csv
import hashlib
import io
import json
from pathlib import Path
import sys
import tempfile

from smoke_web_plan_routes import LocalDesk

def smoke(python,source):
    raw=source.read_bytes()
    assert hashlib.sha256(raw).hexdigest()=="175ecbc52d351e0e0d9aa00605de09425b3a4826c5db294fabcbc24bcba955ab"
    with tempfile.TemporaryDirectory() as td:
        root=Path(td);desk=LocalDesk(python,root)
        try:
            state=desk.request("GET","/api/desk")
            def act(action,**kw):
                nonlocal state
                state=desk.request("POST","/api/"+action,{"revision":state["revision"],**kw})
            act("idea",goal="记录葡萄干形状并预测真实品种")
            act("answer",field="answer_kind",value="category");act("answer",field="input_kind",value="table")
            records=list(csv.reader(io.StringIO(raw.decode("utf-8-sig"))))
            chosen=[dict(name=c,role="answer" if c=="Class" else "number") for c in records[0]]
            req=dict(revision=state["revision"],fields=chosen,confirmed=True)
            desk.request("POST","/api/collection-template",req,409)
            act("confirm");before=desk.request("GET","/api/desk")
            desk.request("POST","/api/collection-template",{**req,"confirmed":False},409)
            r=desk.request("POST","/api/collection-template",req)["collection_template"]
            sheet=base64.b64decode(r["data_base64"])
            assert list(csv.reader(io.StringIO(sheet.decode("utf-8-sig"))))==[records[0]]
            assert r["records"]==0 and desk.request("GET","/api/desk")==before
            # Fill only with existing real measurements, not invented records.
            filled=sheet+raw.split(b"\n",1)[1]
            act("private-import",source_revision=None,private_revision=None,content_base64=base64.b64encode(filled).decode())
            p=state["private_source"]
            assert p["columns"]==r["columns"]
            act("private-roles",private_revision=p["private_revision"],roles=r["roles"],inputs_confirmed=True,groups_confirmed=True)
            act("private-audit",private_revision=state["private_source"]["private_revision"],previous_audit=None,previous_plan=None,choices={})
            audit=state["private_source"]["trial"]["audit"]
            assert audit["rows"]==900 and state["training_started"] is False
            desk.request("POST","/api/collection-template",req,409)
            assert not list(root.rglob("*.joblib"))
            act("idea",goal="另一项研究")
            desk.request("POST","/api/collection-template",req,409)
            return dict(header_columns=len(chosen),header_rows=0,filled_actual_records=audit["rows"],source_sha256=hashlib.sha256(raw).hexdigest(),template_sha256=r["csv_sha256"],explicit_consent_and_stale_rejected=True,template_not_saved_or_trained=True)
        finally:desk.close()
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("source",type=Path);p.add_argument("--python",default=sys.executable);a=p.parse_args()
    print(json.dumps(smoke(a.python,a.source),indent=2))
