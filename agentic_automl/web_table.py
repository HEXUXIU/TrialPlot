"""Local inference from a completed private measurement/classification trial."""
import csv
import hashlib
import io
import json
from pathlib import Path
import threading
from zipfile import ZipFile

from .csv_header import _csv_records, _validated_columns
from .private_execute import current_execution
from .web_text import _selection
from .web_export import portable_private_model

MAX_ROWS = 32
MAX_COLS = 64
MAX_BYTES = 32*1024
_SLOT = threading.BoundedSemaphore(1)


def _csv_bytes(columns,rows):
    stream=io.StringIO(newline="")
    csv.writer(stream).writerows([columns,*rows])
    return stream.getvalue().encode("utf-8")


def _parse(kind,columns,categories,rows):
    if kind=="table-classification":
        from .core import _read_csv
        x,_,_,_=_read_csv(Path("."),"",training=False,expected_columns=columns,
                          categorical_columns=categories,snapshot=_csv_bytes(columns,rows))
        return x
    from .numeric_trial import _number
    return [[_number(v,i+2,j,"measurement") for j,v in enumerate(row)] for i,row in enumerate(rows)]


def _source_rows(raw,columns):
    with io.TextIOWrapper(io.BytesIO(raw),newline="",encoding="utf-8-sig") as f:
        records=_csv_records(f)
        _,header=next(records,(1,None));header=_validated_columns(header)
        positions=[header.index(c) for c in columns]
        rows=[]
        for _,row in records:
            if len(row)!=len(header):raise ValueError("audited source schema differs")
            rows.append([row[i] for i in positions])
        return rows


def _new_only(new,original):
    new_keys={tuple(row) for row in new}
    if len(new_keys)!=len(new) or any(tuple(row) in new_keys for row in original):
        raise ValueError("choose distinct input records not in the audited table")


def predict(path,data,kind):
    if (kind not in ("table-classification","numeric-prediction") or not isinstance(data,dict)
            or set(data)!={"revision","private_revision","plan_revision","plan_sha256","model_sha256","columns","rows","same_units"}
            or data["same_units"] is not True):
        raise ValueError("confirm the current model and matching measurement units")
    columns=data["columns"];rows=data["rows"]
    if (not isinstance(columns,list) or not 1<=len(columns)<=MAX_COLS
            or not all(isinstance(v,str) and v for v in columns) or len(set(columns))!=len(columns)
            or not isinstance(rows,list) or not 1<=len(rows)<=MAX_ROWS
            or any(not isinstance(r,list) or len(r)!=len(columns) for r in rows)
            or any(not isinstance(v,str) or not v.strip() or len(v)>128 or "\x00" in v for r in rows for v in r)):
        raise ValueError("choose bounded complete input records in the saved column order")
    if sum(len(v.encode("utf-8")) for r in rows for v in r)>MAX_BYTES:
        raise ValueError("input exceeds local measurement budget")
    if not _SLOT.acquire(blocking=False):raise ValueError("another measurement prediction is in progress")
    try:
        card,original=_selection(path,data,kind)
        roles=card["roles"]
        expected=[c for c in card["columns"] if roles[c] in ("number","category")]
        categories=[c for c in expected if roles[c]=="category"]
        if columns!=expected or (kind=="numeric-prediction" and categories):
            raise ValueError("input columns or order differ from the saved model")
        x=_parse(kind,columns,categories,rows)
        old=_parse(kind,columns,categories,_source_rows(original,columns))
        _new_only(x,old)
        model_name,manifest_name=(("model.joblib","model-manifest.json") if kind=="table-classification"
                                  else ("numeric-model.joblib","numeric-manifest.json"))
        with portable_private_model(path,data["revision"],data["private_revision"],data["plan_revision"],data["plan_sha256"]) as (packed,_):
            with ZipFile(packed) as z:
                if sorted(z.namelist())!=sorted([model_name,manifest_name,"README.md","input-template.csv"]):
                    raise ValueError("unexpected local model export")
                manifest=json.loads(z.read(manifest_name))
                raw=z.read(model_name)
        if hashlib.sha256(raw).hexdigest()!=data["model_sha256"] or manifest.get("model_sha256")!=data["model_sha256"]:
            raise ValueError("model fingerprint differs")
        category_notice=None
        if kind=="table-classification":
            from .bundle_check import installed_environment
            from .decision import predict_bundle
            from .categorical import unseen_category_report
            import joblib
            import numpy as np
            from threadpoolctl import threadpool_limits
            if (manifest.get("input_columns")!=columns or manifest.get("categorical_columns",[])!=categories
                    or manifest.get("environment")!=installed_environment()):
                raise ValueError("restore the exact model schema and environment")
            bundle=joblib.load(io.BytesIO(raw))
            if (not isinstance(bundle,dict) or bundle.get("features")!=columns or bundle.get("categorical_columns",[])!=categories):
                raise ValueError("model contents differ from the verified schema")
            with threadpool_limits(limits=1):
                predictions=np.asarray(predict_bundle(bundle,x))
                category_notice=unseen_category_report(bundle,x)
            classes=bundle["model"].classes_
            if predictions.shape!=(len(rows),) or not np.isin(predictions,classes).all():
                raise ValueError("invalid class predictions")
            values=predictions.tolist()
        else:
            from .numeric_run import _predict_rows, MODEL_KIND
            if manifest.get("kind")!=MODEL_KIND or manifest.get("feature_columns")!=columns:
                raise ValueError("saved measurement schema differs")
            values=_predict_rows(manifest,raw,x).tolist()
        if _selection(path,data,kind)!=(card,original):
            raise ValueError("source changed during prediction")
        current=current_execution(path,data["revision"],data["private_revision"],data["plan_revision"],data["plan_sha256"])
        if (not current or current["state"]!="run_complete" or current["result"]["model_sha256"]!=data["model_sha256"]):
            raise ValueError("model changed during prediction")
        return {"records":len(rows),"predictions":[{"record":i+1,"answer":v} for i,v in enumerate(values)],
                "model_sha256":data["model_sha256"],"category_check":category_notice,"retrained":False}
    finally:_SLOT.release()
