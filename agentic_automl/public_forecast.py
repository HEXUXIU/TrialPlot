"""Reviewed public series to an explicitly confirmed one-step rolling forecast."""
from contextlib import nullcontext
import json
from pathlib import Path
import tempfile

from .public_data import _digest,_local
from .public_trial import check_public_bundle,MAX_LOCAL_BYTES
from .numeric_run import _decode_json,_same_json
from .forecast_check import check_forecast_data


def draft_public_forecast(bundle,goal,output,*,validation_start,review_start,lag_steps,
                          use_all_eligible_history=False):
    from .core import validate_new_run_path
    if not isinstance(goal,str) or not goal.strip() or len(goal)>4096:
        raise ValueError("write the original research idea in 1–4096 characters")
    if use_all_eligible_history is not True:
        raise ValueError("explicitly choose all eligible earlier training observations")
    bundle,output=Path(bundle).absolute(),Path(output).absolute()
    if output.resolve()==bundle.resolve() or bundle.resolve() in output.resolve().parents:
        raise ValueError("choose an output folder separate from the prepared public data")
    validate_new_run_path(output)
    check=check_public_bundle(bundle)
    if "reviewed_goal_sha256" in check and check["reviewed_goal_sha256"]!=_digest(goal.encode("utf-8")):
        raise ValueError("the research idea differs from the source discussion; preserve the original idea or review a separate source")
    c=check["candidate"]
    if c["kind"]!="rolling-forecast":
        raise ValueError("choose a reviewed public rolling series; for point prediction use draft-public-trial")
    if not isinstance(lag_steps,(list,tuple)):
        raise ValueError("choose explicit earlier observation steps")
    audit=check_forecast_data(bundle/"data.csv",c["time_column"],c["answer_column"],
                              time_basis=c["time_basis"],step_minutes=c["step_minutes"],
                              validation_start=validation_start,review_start=review_start,lag_steps=lag_steps)
    if audit["csv_sha256"]!=check["csv_sha256"]:
        raise ValueError("public series changed while drafting")
    if any(audit["partitions"][role]["eligible_records"]<minimum
           for role,minimum in (("training_pool",8),("validation",4),("review",4))):
        raise ValueError("need at least 8/4/4 eligible training, validation and review records; revise boundaries or past-label requirements")
    return dict(state="public_forecast_draft_not_started",source_check=check,goal=goal,bundle=str(bundle),
                output=str(output),use_all_eligible_history=True,audit=audit,training_started=False,
                owner_review_required=True,
                note="Review the original idea, chronological boundaries, exact earlier observations and counts. One step at a time only, with earlier labels already observed; not a fixed multi-step forecast.")


def run_public_forecast(bundle,draft_path,*,confirmed_draft_sha256,
                     before_fit=None, publish_guard=nullcontext, extra_export=None):
    from .core import new_run
    from .forecast_run import run_forecast
    raw=_local(draft_path,MAX_LOCAL_BYTES)
    if _digest(raw)!=confirmed_draft_sha256:
        raise ValueError("public forecast draft changed; review the current draft")
    draft=_decode_json(raw,max_bytes=MAX_LOCAL_BYTES)
    audit=draft.get("audit")
    if (draft.get("state")!="public_forecast_draft_not_started" or draft.get("training_started") is not False
        or not isinstance(audit,dict) or not isinstance(draft.get("output"),str)):
        raise ValueError("use the reviewed public forecast draft")
    output=Path(draft["output"])
    replay=draft_public_forecast(bundle,draft.get("goal"),output,
                     validation_start=audit.get("validation_start"),review_start=audit.get("review_start"),
                     lag_steps=audit.get("lag_steps"),use_all_eligible_history=draft.get("use_all_eligible_history"))
    if not _same_json(draft,replay):
        raise ValueError("source, goal or chronological audit changed; review a new forecast draft")
    check=replay["source_check"];path=Path(bundle).absolute()/"data.csv"
    review_raw=None
    if "source_review_sha256" in check:
        from .source_review import MAX_REVIEW_BYTES
        review_raw=_local(Path(bundle)/"source-review.json",MAX_REVIEW_BYTES)
        if _digest(review_raw)!=check["source_review_sha256"]:
            raise ValueError("source discussion changed before the reviewed forecast")
    with new_run(output,publish_guard=publish_guard) as tmp:
        if before_fit is not None:
            before_fit()
        inner=tmp/"model"
        with tempfile.TemporaryDirectory(dir=tmp) as private:
            f=Path(private)/"audit.json"
            f.write_text(json.dumps(replay["audit"]),encoding="utf-8")
            report=run_forecast(path,f,inner)
        receipt=dict(state="public_forecast_exported",source_check=check,goal=replay["goal"],
                     confirmed_draft_sha256=confirmed_draft_sha256,model_folder="model",
                     model_report_sha256=_digest((inner/"report.json").read_bytes()),
                     one_step_rolling=True,all_eligible_history_used=True)
        (tmp/"public-forecast-draft.json").write_bytes(raw)
        if review_raw is not None:(tmp/"source-review.json").write_bytes(review_raw)
        (tmp/"public-forecast-receipt.json").write_text(json.dumps(receipt,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
        if extra_export is not None:
            extra_export(tmp,receipt)
    return dict(**receipt,report=report)
