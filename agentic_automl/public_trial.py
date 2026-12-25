"""Verified public-source handoff to the normal, separately approved local trial."""
from contextlib import nullcontext
import json
import os
from pathlib import Path
import tempfile

from .public_data import candidate, _digest, _local
from .numeric_run import _decode_json, _same_json

# Independent, fixed derived-byte fingerprints for this reviewed registry.
# Do not accept a modified CSV merely because someone updated its manifest.
DERIVED_PINS={
 ("raisin","Class"):"47d7b6ae8b3b89d2349f3794a446e0196b3f9f140917920280273ded3f44dc83",
 ("concrete-slump","SLUMP(cm)"):"82a61d0743424487751e105ade59406df87899f363b9ff86a43e4ee51e0d633c",
 ("concrete-slump","FLOW(cm)"):"1a0fc4a2be7611a870c9fe20bd269b2165a31b19514191f4103d8fb6441ba3ed",
 ("concrete-slump","Compressive Strength (28-day)(Mpa)"):"097eb23f85791352e43d6507fe3ee6ce1a4aab71dcedc6e15c01a92024eee785",
 ("building-energy","heating_load"):"fe0016aa309d6895cf248d5cdb76ec910c5ec0efb3b0208e9fc4ad8d0b083200",
 ("building-energy","cooling_load"):"33df9af004c302647434260c0f320ce28a0e64fac061d7dbc0d3a4154b277341",
 ("yacht-resistance","residuary_resistance_per_displacement"):"490c84473b7d4b3432d810a12374997df3dd03e03654f73194f6f4f2e5b62fd6",
 ("seoul-bike-hours","rented_bike_count"):"626385db0b8c1d1b6481f80f0dc98c872513416612733bfdfe2c4082c142a8ab",
}
MAX_LOCAL_BYTES=128*1024


def check_public_bundle(bundle):
    raw=_local(bundle/"source-manifest.json",MAX_LOCAL_BYTES)
    record=_decode_json(raw,max_bytes=MAX_LOCAL_BYTES)
    c=record.get("candidate")
    if not isinstance(c,dict) or not isinstance(c.get("source"),str) or not isinstance(c.get("answer_column"),str):
        raise ValueError("use the prepared public-source manifest")
    source,target=c["source"],c["answer_column"]
    expected=candidate(source,target)
    pin=DERIVED_PINS[(source,target)]
    if (not _same_json(c,expected) or record.get("state")!="public_data_prepared"
            or record.get("csv_file")!="data.csv"
            or record.get("csv_sha256")!=pin
            or record.get("acquisition") not in ("public_download","verified_local_snapshot")
            or record.get("training_started") is not False
            or record.get("owner_review_required") is not True):
        raise ValueError("prepared source manifest differs from the reviewed public candidate")
    data=_local(bundle/"data.csv",512*1024 if expected["kind"]=="rolling-forecast" else MAX_LOCAL_BYTES)
    if _digest(data)!=pin:
        raise ValueError("prepared data differs from the independently pinned public CSV")
    result=dict(state="public_bundle_verified",candidate=expected,csv_sha256=pin,
                manifest_sha256=_digest(raw),training_started=False,owner_review_required=True,
                note="Exact registered table and candidate metadata match. Acquisition method and human approval are not authenticated.")
    review_path=bundle/"source-review.json"
    if "source_review_sha256" in record or os.path.lexists(review_path):
        from .source_review import MAX_REVIEW_BYTES,verified_source_review
        review_raw=_local(review_path,MAX_REVIEW_BYTES)
        if _digest(review_raw)!=record.get("source_review_sha256"):
            raise ValueError("prepared source discussion fingerprint differs")
        review=verified_source_review(review_raw,require_ready=True)
        if not _same_json(review["source_candidate"],expected):
            raise ValueError("prepared source discussion refers to a different candidate")
        result.update(source_review_sha256=_digest(review_raw),reviewed_goal_sha256=review["goal_sha256"])
    return result


def draft_public_trial(bundle,goal,budget,output,*,seed=17):
    from .core import validate_new_run_path
    from .proposal import draft_csv_plan
    from .numeric_trial import check_numeric_target
    if not isinstance(goal,str) or not goal.strip() or len(goal)>4096:
        raise ValueError("write the intended goal in 1–4096 characters")
    if type(budget) is not int or budget<1:
        raise ValueError("choose a positive whole-number training answer budget")
    if type(seed) is not int or not 0<=seed<2**32:
        raise ValueError("invalid seed")
    bundle,output=bundle.absolute(),output.absolute()
    if output.resolve()==bundle.resolve() or bundle.resolve() in output.resolve().parents:
        raise ValueError("choose an output folder separate from the prepared public data")
    validate_new_run_path(output)
    check=check_public_bundle(bundle)
    if "reviewed_goal_sha256" in check and check["reviewed_goal_sha256"]!=_digest(goal.encode("utf-8")):
        raise ValueError("the research idea differs from the source discussion; preserve the original idea or review a separate source")
    c=check["candidate"];path=bundle/"data.csv"
    if c["kind"]=="rolling-forecast":
        raise ValueError("use draft-public-forecast with explicit time boundaries and past-label choices")
    if c["kind"]=="table-classification":
        proposal=draft_csv_plan(path,goal,c["answer_column"],output/"model",budget=budget,seed=seed)
        if proposal["csv_snapshot_sha256"]!=check["csv_sha256"] or proposal["input_columns"]!=c["input_columns"]:
            raise ValueError("public table changed while drafting")
    else:
        proposal=check_numeric_target(path,c["answer_column"],c["input_columns"],group=c.get("group_column"),seed=seed)
        if proposal["csv_sha256"]!=check["csv_sha256"]:
            raise ValueError("public table changed while drafting")
        if not 8<=budget<=proposal["training_pool_records"]:
            raise ValueError("choose at least 8 training answers and no more than the drafted training pool")
    return dict(state="public_trial_draft_not_started",source_check=check,goal=goal,budget=budget,seed=seed,
                output=str(output),bundle=str(bundle),proposal=proposal,training_started=False,
                owner_review_required=True,
                note="Review the original idea, source limitations, proposed target, training and separate evaluation counts and output. No inference of goal suitability or consent.")


def run_public_trial(bundle,draft_path,*,confirmed_draft_sha256,
                     before_fit=None, publish_guard=nullcontext, extra_export=None):
    from .core import new_run,run
    from .options import ESTIMATORS
    from .numeric_run import run_numeric
    raw=_local(draft_path,MAX_LOCAL_BYTES)
    if _digest(raw)!=confirmed_draft_sha256:
        raise ValueError("public trial draft changed; review the current draft before training")
    draft=_decode_json(raw,max_bytes=MAX_LOCAL_BYTES)
    if (draft.get("state")!="public_trial_draft_not_started" or not isinstance(draft.get("output"),str)
            or draft.get("training_started") is not False):
        raise ValueError("use the reviewed public trial draft")
    output=Path(draft["output"])
    # Reconstruct the entire reviewed draft from the fixed source and explicit
    # answers, rather than running command strings or trusting nested fields.
    replay=draft_public_trial(bundle,draft.get("goal"),draft.get("budget"),output,seed=draft.get("seed"))
    if not _same_json(draft,replay):
        raise ValueError("source, goal, budget, or proposal changed; review a new draft")
    check=replay["source_check"];c=check["candidate"];p=replay["proposal"]
    path=bundle.absolute()/"data.csv";budget=replay["budget"];seed=replay["seed"]
    review_raw=None
    if "source_review_sha256" in check:
        from .source_review import MAX_REVIEW_BYTES
        review_raw=_local(bundle/"source-review.json",MAX_REVIEW_BYTES)
        if _digest(review_raw)!=check["source_review_sha256"]:
            raise ValueError("source discussion changed before the reviewed trial; no training started")
    with new_run(output,publish_guard=publish_guard) as tmp:
        if before_fit is not None:
            before_fit()
        inner=tmp/"model"
        if c["kind"]=="table-classification":
            batch=max(min(50,budget),(budget+30)//31)
            report=run(replay["goal"],None,path,c["answer_column"],inner,budget,batch,seed,"critic",tuple(ESTIMATORS),
                       planner="reviewed public-source trial",
                       expected_csv_sha256=check["csv_sha256"],expected_split_sha256=p["csv_split_sha256"],
                       expected_schema_sha256=p["csv_schema_sha256"])
        else:
            # The native numeric executor performs its own exact snapshot
            # replay before fitting. Supply only the checked numeric proposal.
            with tempfile.TemporaryDirectory(dir=tmp) as private:
                f=Path(private)/"numeric-draft.json"
                f.write_text(json.dumps(p),encoding="utf-8")
                report=run_numeric(path,f,budget,inner)
        receipt=dict(state="public_trial_exported",source_check=check,goal=replay["goal"],training_budget=budget,
                     confirmed_draft_sha256=confirmed_draft_sha256,model_folder="model",
                     model_report_sha256=_digest((inner/"report.json").read_bytes()))
        (tmp/"public-trial-draft.json").write_bytes(raw)
        if review_raw is not None:
            (tmp/"source-review.json").write_bytes(review_raw)
        (tmp/"public-trial-receipt.json").write_text(json.dumps(receipt,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
        if extra_export is not None:
            extra_export(tmp,receipt)
    return dict(**receipt,report=report)
