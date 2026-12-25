"""Execute an exact separately confirmed current desk plan and retain evidence."""
from contextlib import closing,contextmanager
import json
from pathlib import Path
import sqlite3
import tempfile

from .desk_prepare import _ready
from .desk_trial import MAX_DESK_TRIAL_BYTES, replay_desk_trial, _snapshot
from .idea_revision import _open
from .numeric_run import _decode_json
from .public_data import _digest,_local
from .public_forecast import run_public_forecast
from .public_trial import run_public_trial


def run_desk_trial(path,draft_path,*,confirmed_draft_sha256):
    """One local native fit, no retry; stale results never get published.

    The revision is checked just before starting and again under a short
    writer lock around the final output rename. An edit after the start
    check can allow work to run but cannot publish an obsolete result.
    """
    raw=_local(draft_path,MAX_DESK_TRIAL_BYTES)
    if _digest(raw)!=confirmed_draft_sha256:
        raise ValueError("desk trial proposal changed; confirm the exact current draft before training")
    draft=replay_desk_trial(path,_decode_json(raw,max_bytes=MAX_DESK_TRIAL_BYTES))
    rev,src=draft["desk_revision"],draft["desk_source_revision"]
    native=draft["native_draft"]
    expected=native["source_check"]["source_review_sha256"]
    rolling=draft["kind"]=="rolling-forecast"
    prefix="public-forecast" if rolling else "public-trial"

    def before_fit():
        try:
            latest,_=_snapshot(path,rev,src)
            if _digest(latest)!=expected:
                raise ValueError("source discussion changed")
        except (ValueError,OSError) as exc:
            raise ValueError(f"{exc}; no training started") from None

    @contextmanager
    def publish_guard():
        try:
            db=_open(path,write=True)
        except (sqlite3.Error,ValueError,OSError) as exc:
            raise ValueError(f"{exc}; training may have run, no current desk result was published") from None
        with closing(db):
            try:
                db.execute("BEGIN IMMEDIATE")
                latest,_=_ready(db,rev,src)
                if _digest(latest)!=expected:
                    raise ValueError("source discussion changed")
            except (sqlite3.Error,ValueError,OSError) as exc:
                raise ValueError(f"{exc}; training may have run, no current desk result was published") from None
            try:
                yield
            finally:
                # An error after the rename must not assert that nothing
                # was published. Let exceptional cleanup failures surface.
                db.rollback()


    receipt={}
    def extra_export(tmp,native_receipt):
        receipt.update(state="desk_trial_exported",kind=draft["kind"],desk_revision=rev,
              desk_source_revision=src,confirmed_draft_sha256=confirmed_draft_sha256,
              native_draft_sha256=native_receipt["confirmed_draft_sha256"],
              native_receipt_file=prefix+"-receipt.json",
              native_receipt_sha256=_digest((tmp/(prefix+"-receipt.json")).read_bytes()),
              model_folder="model",model_report_sha256=native_receipt["model_report_sha256"],
              note="Historical result of the explicitly confirmed proposal; no automatic retry, no claim of future accuracy.")
        (tmp/"desk-trial-draft.json").write_bytes(raw)
        (tmp/"desk-trial-receipt.json").write_text(json.dumps(receipt,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")

    with tempfile.TemporaryDirectory(prefix="trialplot-desk-native-") as td:
        inner=Path(td)/"native.json"
        native_raw=(json.dumps(native,ensure_ascii=False,sort_keys=True,separators=(",",":"))+"\n").encode()
        inner.write_bytes(native_raw)
        execute=run_public_forecast if rolling else run_public_trial
        native_result=execute(Path(native["bundle"]),inner,
                              confirmed_draft_sha256=_digest(native_raw),
                              before_fit=before_fit,publish_guard=publish_guard,extra_export=extra_export)
    return dict(**receipt,native_result=native_result)
