"""One current, explicitly drafted local plan per reviewed source revision."""
from contextlib import closing
import json
import os
from pathlib import Path
import re
import secrets
import tempfile

from .desk_prepare import _ready
from .desk_trial import MAX_DESK_TRIAL_BYTES, draft_desk_trial, replay_desk_trial
from .idea_revision import _open
from .numeric_run import _decode_json
from .public_data import _digest, _local


def _read(path, bundle):
    if not path.exists() and not path.is_symlink():
        return None, None
    if path.is_symlink():
        raise ValueError("choose a regular local proposal")
    raw = _local(path, MAX_DESK_TRIAL_BYTES)
    draft = _decode_json(raw, max_bytes=MAX_DESK_TRIAL_BYTES)
    native = draft.get("native_draft")
    if not isinstance(native, dict) or native.get("bundle") != str(bundle):
        raise ValueError("saved proposal refers to a different local bundle")
    output = native.get("output")
    if not isinstance(output, str):
        raise ValueError("proposal lacks a local output")
    output = Path(output)
    if output.parent != bundle.parent or not re.fullmatch(r"trial-[0-9a-f]{32}", output.name):
        raise ValueError("proposal refers to an unexpected output")
    return raw, draft


def _counts(draft):
    kind, n = draft["kind"], draft["native_draft"]
    if kind == "rolling-forecast":
        a = n["audit"]
        p = a["partitions"]
        return dict(training=p["training_pool"]["eligible_records"],
                    training_pool=p["training_pool"]["eligible_records"],
                    validation=p["validation"]["eligible_records"],
                    review=p["review"]["eligible_records"],
                    validation_start=a["validation_start"], review_start=a["review_start"],
                    lag_steps=a["lag_steps"], missing_history=a["records_missing_any_lag"])
    p = n["proposal"]
    if kind == "table-classification":
        return dict(training=n["budget"], training_pool=p["example_accounting"]["training_pool_records"],
                    validation=p["validation_examples"], review=p["final_test_examples"])
    return dict(training=n["budget"], training_pool=p["training_pool_records"],
                validation=p["validation_records"], review=p["review_records"])


def marker_path(draft):
    output=Path(draft["native_draft"]["output"])
    return output.parent/(output.name+".execution.json")


def current_plan(desk, bundle):
    raw, draft = _read(bundle.parent/"plan.json", bundle)
    if raw is None:
        return None
    marker=marker_path(draft)
    if marker.exists() or marker.is_symlink():
        from .web_run import read_run
        from .desk_trial import _snapshot
        latest,_=_snapshot(desk,draft["desk_revision"],draft["desk_source_revision"])
        if _digest(latest)!=draft["native_draft"]["source_check"]["source_review_sha256"]:
            raise ValueError("source review changed")
        return dict(sha256=_digest(raw),kind=draft["kind"],**_counts(draft),**read_run(raw,draft))
    checked = replay_desk_trial(desk, draft)
    return dict(state="plan_ready_not_started", sha256=_digest(raw), kind=checked["kind"],
                **_counts(checked))


def save_plan(desk, bundle, revision, source_revision, previous, choices):
    path = bundle.parent/"plan.json"
    # Both concurrent browser clients and cooperating CLI edits are serialized
    # only for the final compare-and-publish. No training during this action.
    raw, old = _read(path, bundle)
    if (None if raw is None else _digest(raw)) != previous:
        raise ValueError("proposal has changed")
    if old is not None:
        m=marker_path(old)
        if m.exists() or m.is_symlink():
            raise ValueError("submitted proposal cannot be overwritten")
        replay_desk_trial(desk, old)
    output = bundle.parent/("trial-"+secrets.token_hex(16))
    draft = draft_desk_trial(desk, bundle, output, expected_revision=revision,
                             expected_source_revision=source_revision, **choices)
    encoded = (json.dumps(draft, ensure_ascii=False, sort_keys=True, separators=(",",":"))+"\n").encode()
    if len(encoded)>MAX_DESK_TRIAL_BYTES:
        raise ValueError("proposal too large")
    with closing(_open(desk, write=True)) as db:
        db.execute("BEGIN IMMEDIATE")
        try:
            latest,_ = _ready(db, revision, source_revision)
            if _digest(latest) != draft["native_draft"]["source_check"]["source_review_sha256"]:
                raise ValueError("source review changed")
            current,_ = _read(path, bundle)
            if current != raw:
                raise ValueError("proposal changed before publication")
            if old is not None and (m.exists() or m.is_symlink()):
                raise ValueError("submitted proposal cannot be overwritten")
            with tempfile.NamedTemporaryFile(dir=bundle.parent, prefix=".plan-", delete=False) as tmp:
                temp = Path(tmp.name)
                try:
                    tmp.write(encoded)
                    tmp.flush()
                    os.fsync(tmp.fileno())
                    tmp.close()
                    os.replace(temp, path)
                finally:
                    if temp.exists():
                        temp.unlink()
        finally:
            db.rollback()
