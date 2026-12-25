"""Explicit one-shot local execution and durable, non-deserializing result view."""
from contextlib import closing
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile
import threading

from .desk_prepare import _ready
from .desk_run import run_desk_trial
from .desk_trial import replay_desk_trial
from .idea_revision import _open
from .numeric_run import _decode_json
from .public_data import _digest, _local
from .web_plan import _read, _counts, marker_path


def _record(path, value):
    raw=(json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False)+"\n").encode()
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".run-", delete=False) as f:
        temp=Path(f.name)
        try:
            f.write(raw);f.flush();os.fsync(f.fileno());f.close()
            os.replace(temp,path)
        finally:
            if temp.exists():
                temp.unlink()


def _regular(path, limit):
    if path.is_symlink() or not path.is_file():
        raise ValueError("expected a regular local export file")
    return _local(path,limit)


def _json(path, limit=512*1024):
    raw=_regular(path,limit)
    return raw, _decode_json(raw,max_bytes=limit)


def _model_hash(path):
    if path.is_symlink() or not path.is_file():
        raise ValueError("model file is missing")
    size=0;h=hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda:f.read(1024*1024),b""):
            size+=len(block)
            if size>128*1024*1024:
                raise ValueError("local model exceeds verified size limit")
            h.update(block)
    if not size:raise ValueError("model is empty")
    return h.hexdigest(),size


FILES={
    "text-classification":("text-manifest.json","text-model.joblib"),
    "table-classification":("model-manifest.json","model.joblib"),
    "numeric-prediction":("numeric-manifest.json","numeric-model.joblib"),
    "rolling-forecast":("forecast-manifest.json","forecast-model.joblib"),
}


def _inspect(raw, draft):
    """Verify the native receipt chain and fixed model bytes, not Joblib safety."""
    out=Path(draft["native_draft"]["output"]);kind=draft["kind"]
    if out.is_symlink() or not out.is_dir() or (out/"model").is_symlink() or not (out/"model").is_dir():
        raise ValueError("export directory is missing or not local")
    if _regular(out/"desk-trial-draft.json",256*1024)!=raw:
        raise ValueError("export refers to another proposal")
    receipt_raw,receipt=_json(out/"desk-trial-receipt.json")
    expected="public-forecast-receipt.json" if kind=="rolling-forecast" else "public-trial-receipt.json"
    for k,v in dict(state="desk_trial_exported",kind=kind,desk_revision=draft["desk_revision"],
                    desk_source_revision=draft["desk_source_revision"],confirmed_draft_sha256=_digest(raw),
                    native_receipt_file=expected,model_folder="model").items():
        if receipt.get(k)!=v:raise ValueError("export receipt differs from the submitted proposal")
    native_raw,native=_json(out/expected)
    native_plan_raw,native_plan=_json(out/expected.replace("-receipt.json","-draft.json"))
    if (native_plan!=draft["native_draft"] or _digest(native_plan_raw)!=receipt["native_draft_sha256"]
        or native.get("source_check")!=draft["native_draft"]["source_check"]
        or native.get("model_folder")!="model"
        or _digest(native_raw)!=receipt["native_receipt_sha256"] or
        native.get("confirmed_draft_sha256")!=receipt["native_draft_sha256"] or
        native.get("model_report_sha256")!=receipt["model_report_sha256"]):
        raise ValueError("native receipt differs")
    model=out/"model";report_raw,report=_json(model/"report.json",2*1024*1024)
    if _digest(report_raw)!=receipt["model_report_sha256"]:
        raise ValueError("model report differs")
    proof,result=_verified_model(model,kind,_counts(draft))
    if proof["report_sha256"]!=receipt["model_report_sha256"]:
        raise ValueError("model report differs")
    return dict(receipt_sha256=_digest(receipt_raw),**proof),result


def _verified_model(model,kind,counts):
    if model.is_symlink() or not model.is_dir():raise ValueError("missing local model")
    report_raw,report=_json(model/"report.json",2*1024*1024)
    manifest_name,model_name=FILES[kind]
    manifest_raw,manifest=_json(model/manifest_name)
    sha,size=_model_hash(model/model_name)
    if manifest.get("model" if kind=="table-classification" else "model_file")!=model_name or manifest.get("model_sha256")!=sha:
        raise ValueError("model fingerprint differs")
    if kind=="table-classification":
        scores,base=report["test"],report["held_out_baseline"]
        used=report["existing_answer_use"]
        observed=(used["training_records"],used["validation_records"],used["final_check_records"])
        if scores["size"]!=counts["review"]:raise ValueError("review count differs")
        metrics=dict(accuracy=scores["accuracy"],balanced_accuracy=scores["balanced_accuracy"],
                     reference_balanced_accuracy=base["balanced_accuracy"])
    elif kind=="text-classification":
        from .text_run import KIND
        draft=counts["native"];audit=draft["audit"];config=manifest.get("config",{})
        if (manifest.get("kind")!=KIND or report.get("state")!="text_model_exported" or
                report.get("draft")!=draft or report.get("training_per_category")!=counts["choices"]["training_per_category"] or
                manifest.get("review_origin")!={"csv_sha256":audit["csv_sha256"],"target_column":audit["target_column"]} or
                config.get("text_column")!=audit["text_column"] or config.get("text_policy")!=audit["text_policy"]):
            raise ValueError("text report or manifest differs from confirmed proposal")
        scores,base=report["review"],report["constant_answer_reference_review"]
        observed=tuple(report[k] for k in ("training_records","validation_records","review_records"))
        for score in (scores,base):
            if (score["records"]!=counts["review"] or type(score["correct"]) is not int or
                    not 0<=score["correct"]<=score["records"] or not 0<=score["balanced_accuracy"]<=1):
                raise ValueError("invalid text review counts")
        metrics=dict(accuracy=scores["correct"]/scores["records"],balanced_accuracy=scores["balanced_accuracy"],
                     correct=scores["correct"],reference_correct=base["correct"],
                     reference_balanced_accuracy=base["balanced_accuracy"])
    else:
        scores,base=report["review"],report["median_reference_review"]
        observed=tuple(report[k] for k in (("training_records","validation_records","review_records")
                      if kind=="rolling-forecast" else ("training_labels","validation_labels","review_labels")))
        metrics=dict(mae=scores["mae"],rmse=scores["rmse"],reference_mae=base["mae"])
        if kind=="rolling-forecast":
            metrics["past_observation_mae"]={k:v["mae"] for k,v in report["past_label_reference_review"].items()}
    if observed!=(counts["training"],counts["validation"],counts["review"]):
        raise ValueError("export counts differ from proposal")
    values=[v for k,v in metrics.items() if k!="past_observation_mae"]
    values+=list(metrics.get("past_observation_mae",{}).values())
    if any(type(v) not in (float,int) or not math.isfinite(v) or v<0 for v in values):
        raise ValueError("invalid result metric")
    proof=dict(report_sha256=_digest(report_raw),
               manifest_sha256=_digest(manifest_raw),model_sha256=sha,model_bytes=size)
    return proof,dict(metrics=metrics,model_sha256=sha,model_bytes=size,model_folder=str(model),
                      model_file=model_name,manifest_file=manifest_name,review_records=counts["review"])


def read_run(raw,draft):
    path=marker_path(draft)
    _,record=_json(path,8192)
    if record.get("plan_sha256")!=_digest(raw) or record.get("status") not in ("submitted","failed","complete"):
        raise ValueError("execution record differs")
    if record["status"]=="complete":
        proof,result=_inspect(raw,draft)
        if record.get("proof")!=proof:
            raise ValueError("execution output changed after verification")
        return {"state":"run_complete","result":result}
    return {"state":"run_not_verified" if record["status"]=="failed" else "run_submitted"}


def submit_run(desk,bundle,revision,source_revision,sha):
    plan_path=bundle.parent/"plan.json"
    raw,draft=_read(plan_path,bundle)
    if raw is None or _digest(raw)!=sha:
        raise ValueError("confirm the exact current proposal")
    checked=replay_desk_trial(desk,draft)
    marker=marker_path(checked)
    record=dict(status="submitted",plan_sha256=sha)
    # The same SQLite writer lock as plan replacement and source edits
    # serializes acceptance. Commit the durable acceptance before launching.
    with closing(_open(desk,write=True)) as db:
        db.execute("BEGIN IMMEDIATE")
        try:
            latest,_=_ready(db,revision,source_revision)
            if _digest(latest)!=checked["native_draft"]["source_check"]["source_review_sha256"]:
                raise ValueError("source review changed")
            current,_=_read(plan_path,bundle)
            if current!=raw or marker.exists() or marker.is_symlink():
                raise ValueError("proposal changed or was already submitted")
            _record(marker,record)
        finally:
            db.rollback()

    def work():
        try:
            run_desk_trial(desk,plan_path,confirmed_draft_sha256=sha)
            proof,_=_inspect(raw,checked)
            _record(marker,dict(record,status="complete",proof=proof))
        except Exception as exc:
            # Local bounded diagnostic; never send exception paths or raw data
            # to a browser or external service. A failed run is not retried.
            _record(marker,dict(record,status="failed",error_type=type(exc).__name__,detail=str(exc)[:500]))

    # A disconnected browser cannot cancel or repeat the accepted run.
    # Exit of the process can interrupt a daemon worker: preserve submitted
    # marker, never infer success or launch it again on restarting.
    try:
        threading.Thread(target=work,name="trialplot-local-fit",daemon=True).start()
    except RuntimeError as exc:
        _record(marker,dict(record,status="failed",error_type=type(exc).__name__))
