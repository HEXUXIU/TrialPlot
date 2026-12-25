"""Explicit prediction with the current verified private text model.

The owned CSV already exists on the local desk. Its normalized texts are read
only to reject reuse; prediction inputs are temporary and not appended to it.
"""
from contextlib import closing
import io
from pathlib import Path
from tempfile import TemporaryDirectory
import threading
from zipfile import ZipFile

from .csv_header import _csv_records, _validated_columns
from .idea_revision import _open
from .private_checks import _current, _row
from .private_execute import _execution, current_execution
from .text_check import canonical_text, MAX_TEXT_CHARS
from .text_run import _read_bundle, _prediction_value, _checked_predictions
from .web_export import portable_private_model

MAX_TEXTS = 32
MAX_BYTES = 32 * 1024
_SLOT = threading.BoundedSemaphore(1)


def _selection(path,data,kind="text-classification"):
    with closing(_open(path,write=False)) as db:
        db.execute("BEGIN")
        rev,card,raw=_current(db,data["revision"],data["private_revision"])
        saved=_row(db,rev,card)
        row=_execution(db,data["plan_revision"])
        if (card["kind"]!=kind or not saved or saved["plan_revision"]!=data["plan_revision"]
                or saved["plan_sha256"]!=data["plan_sha256"] or not row or row[:2]!=(data["plan_sha256"],"complete")):
            raise ValueError("review the current completed text proposal")
        return card,raw


def _reject_old(raw, column, values):
    keys={canonical_text(t) for t in values}
    if len(keys)!=len(values):
        raise ValueError("choose different normalized texts")
    with io.TextIOWrapper(io.BytesIO(raw),newline="",encoding="utf-8-sig") as stream:
        records=_csv_records(stream)
        _,header=next(records,(1,None))
        cols=_validated_columns(header)
        index=cols.index(column)
        for _,row in records:
            if len(row)!=len(cols) or canonical_text(row[index]) in keys:
                raise ValueError("choose text not used in the audited examples")


def predict(path,data):
    if not isinstance(data,dict) or set(data)!={"revision","private_revision","plan_revision","plan_sha256","model_sha256","texts"}:
        raise ValueError("confirm the current local text model")
    values=data["texts"]
    if not isinstance(values,list) or not 1<=len(values)<=MAX_TEXTS or any(
        not isinstance(t,str) or not canonical_text(t) or "\x00" in t or max(len(t),len(canonical_text(t)))>MAX_TEXT_CHARS for t in values):
        raise ValueError("choose one to 32 nonblank text records")
    if sum(len(t.encode("utf-8")) for t in values)>MAX_BYTES:
        raise ValueError("text prediction exceeds local input budget")
    if not _SLOT.acquire(blocking=False):
        raise ValueError("another prediction is in progress")
    try:
        card,raw=_selection(path,data)
        col=next((k for k,v in card["roles"].items() if v=="text"),None)
        if col is None:raise ValueError("select a valid text column")
        _reject_old(raw,col,values)
        # The existing guarded exporter snapshots the exact manifest and model
        # bytes verified against the completed execution, not user-supplied paths.
        with TemporaryDirectory(prefix="trialplot-text-predict-") as td:
            root=Path(td)
            with portable_private_model(path,data["revision"],data["private_revision"],data["plan_revision"],data["plan_sha256"]) as (packed,_):
                with ZipFile(packed) as z:
                    if sorted(z.namelist())!=["README.md","input-template.csv","text-manifest.json","text-model.joblib"]:
                        raise ValueError("unexpected text model bundle")
                    for name in ("text-manifest.json","text-model.joblib"):
                        (root/name).write_bytes(z.read(name))
            manifest,config,model_bytes=_read_bundle(root)
            if (manifest["model_sha256"]!=data["model_sha256"]
                    or config["text_column"]!=col):
                raise ValueError("selected model changed")
            # Same native conversion and predictor; the new texts remain in
            # memory rather than being serialized to a temporary data file.
            inputs=[_prediction_value(t,config,i+2) for i,t in enumerate(values)]
            results=_checked_predictions(manifest,config,model_bytes,inputs)
        if _selection(path,data)!=(card,raw):
            raise ValueError("text source changed during prediction")
        current=current_execution(path,data["revision"],data["private_revision"],data["plan_revision"],data["plan_sha256"])
        if (not current or current["state"]!="run_complete"
                or current["result"]["model_sha256"]!=data["model_sha256"]):
            raise ValueError("model changed during prediction")
        return {"records":len(values),"predictions":[{"record":i+1,"answer":v} for i,v in enumerate(results)],
                "model_sha256":data["model_sha256"],"retrained":False}
    finally:
        _SLOT.release()
