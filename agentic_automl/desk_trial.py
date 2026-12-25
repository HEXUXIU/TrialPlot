"""One read-only trial proposal for the currently reviewed public-source desk."""
from contextlib import closing
from pathlib import Path
import sqlite3

from .desk_prepare import _ready
from .idea_revision import _hex_digest, _open
from .numeric_run import _decode_json, _same_json
from .public_data import _digest, _local
from .public_forecast import draft_public_forecast
from .public_trial import check_public_bundle, draft_public_trial

MAX_DESK_TRIAL_BYTES=256*1024


def _snapshot(path, idea_revision, source_revision):
    if not all(_hex_digest(v) for v in (idea_revision,source_revision)):
        raise ValueError("use the current idea and source revisions")
    try:
        with closing(_open(path,write=False)) as db:
            db.execute("BEGIN")
            result=_ready(db,idea_revision,source_revision)
            db.rollback()
        return result
    except sqlite3.Error:
        raise ValueError("could not check current desk; no trial was started") from None


def draft_desk_trial(path,bundle,output,*,expected_revision,expected_source_revision,
                     budget=None,seed=None,validation_start=None,review_start=None,
                     lag_steps=None,use_all_eligible_history=False):
    """Use the existing native draft for the current reviewed goal/source.

    Do not infer a label budget, change the answer, or choose a time
    boundary. The original desk/source tokens are part of the envelope.
    """
    raw,review=_snapshot(path,expected_revision,expected_source_revision)
    source_check=check_public_bundle(Path(bundle))
    if (source_check["candidate"]!=review["source_candidate"] or
            source_check.get("source_review_sha256")!=_digest(raw)
            or source_check.get("reviewed_goal_sha256")!=review["goal_sha256"]):
        raise ValueError("prepared bundle is not the current reviewed source; do not replace the original idea")
    kind=source_check["candidate"]["kind"]
    if kind=="rolling-forecast":
        if budget is not None or seed is not None:
            raise ValueError("rolling forecast uses explicitly agreed historical observations, not a sampled answer budget")
        if not isinstance(validation_start,str) or not isinstance(review_start,str) or lag_steps is None:
            raise ValueError("choose validation/review time boundaries and earlier observations or calendar only")
        native=draft_public_forecast(Path(bundle),review["goal"],Path(output),
             validation_start=validation_start,review_start=review_start,lag_steps=lag_steps,
             use_all_eligible_history=use_all_eligible_history)
    else:
        if any(v is not None for v in (validation_start,review_start,lag_steps)) or use_all_eligible_history is not False:
            raise ValueError("point prediction needs an explicit training answer budget, not forecast boundaries")
        if budget is None:
            raise ValueError("choose the training answer budget before proposing a trial")
        native=draft_public_trial(Path(bundle),review["goal"],budget,Path(output),
                                  seed=17 if seed is None else seed)
    if not _same_json(native["source_check"],source_check):
        raise ValueError("prepared source changed while drafting; review the current source")
    latest,_=_snapshot(path,expected_revision,expected_source_revision)
    if latest!=raw:
        raise ValueError("source discussion changed while drafting; reopen the desk")
    return dict(state="desk_trial_draft_not_started",desk_revision=expected_revision,
                desk_source_revision=expected_source_revision,kind=kind,native_draft=native,
                training_started=False,training_permission=False,owner_review_required=True)


def replay_desk_trial(path, draft):
    """Rebuild everything from explicit choices, never trust a pasted plan."""
    if not isinstance(draft,dict) or draft.get("state")!="desk_trial_draft_not_started":
        raise ValueError("use a saved desk trial proposal")
    native=draft.get("native_draft")
    if not isinstance(native,dict) or not isinstance(native.get("bundle"),str) or not isinstance(native.get("output"),str):
        raise ValueError("desk proposal needs a valid prepared bundle and output")
    if draft.get("kind")=="rolling-forecast":
        audit=native.get("audit")
        if not isinstance(audit,dict):
            raise ValueError("desk forecast proposal needs an exact time audit")
        kwargs=dict(validation_start=audit.get("validation_start"),review_start=audit.get("review_start"),
                    lag_steps=audit.get("lag_steps"),use_all_eligible_history=native.get("use_all_eligible_history"))
    else:
        kwargs=dict(budget=native.get("budget"),seed=native.get("seed"))
    result=draft_desk_trial(path,Path(native["bundle"]),Path(native["output"]),
                    expected_revision=draft.get("desk_revision"),
                    expected_source_revision=draft.get("desk_source_revision"),**kwargs)
    if not _same_json(draft,result):
        raise ValueError("desk trial proposal changed; review the exact new proposal")
    return result


def check_desk_trial(path,draft_path):
    raw=_local(draft_path,MAX_DESK_TRIAL_BYTES)
    draft=_decode_json(raw,max_bytes=MAX_DESK_TRIAL_BYTES)
    result=replay_desk_trial(path,draft)
    return dict(state="desk_trial_checked_not_started",draft_sha256=_digest(raw),
                desk_revision=result["desk_revision"],desk_source_revision=result["desk_source_revision"],
                kind=result["kind"],training_started=False,training_permission=False,owner_review_required=True)
