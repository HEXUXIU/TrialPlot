"""A local, explicitly requested advisory note bound to the exact saved idea."""
from contextlib import closing
import hashlib
import threading
from functools import partial
from pathlib import Path

from .discussion import discuss_local, _local_reply, MAX_REPLY_BYTES
from .idea_revision import _open, _current, _desk_raw
from .handoff import _verified_intent

SCHEMA="""CREATE TABLE IF NOT EXISTS trialplot_discussion_v1 (
    revision TEXT PRIMARY KEY, idea_sha256 TEXT NOT NULL,
    status TEXT NOT NULL CHECK(status IN ('submitted','complete','unavailable')),
    suggestion TEXT, outcome TEXT
)"""
OUTCOMES={"suggestion_ready","model_unavailable","reply_incomplete","reply_unusable","extra_question_not_shown","context_unavailable"}


def _record(db,revision):
    if not db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='trialplot_discussion_v1'").fetchone():return None
    return db.execute("SELECT idea_sha256,status,suggestion,outcome FROM trialplot_discussion_v1 WHERE revision=?",(revision,)).fetchone()


def get_discussion(path,revision,configured):
    with closing(_open(path,write=False)) as db:
        db.execute("BEGIN")
        rev,sha=_current(db)
        if rev!=revision:raise ValueError("current idea changed")
        row=_record(db,revision)
        if row is None:return dict(configured=configured,state="not_requested")
        if row[0]!=sha or row[1] not in ("submitted","complete","unavailable"):
            raise ValueError("invalid advisory record")
        if (row[1]=="complete" and (row[3]!="suggestion_ready" or not isinstance(row[2],str)
                or not 1<=len(row[2].encode("utf-8"))<=MAX_REPLY_BYTES)):
            raise ValueError("invalid advisory text")
        if row[1]!="complete" and row[2] is not None:raise ValueError("invalid advisory status")
        return dict(configured=configured,state=row[1],suggestion=row[2],outcome=row[3])


def submit_discussion(path, revision, backend, model, threads=2):
    if backend is None or model is None:raise ValueError("local discussion is not configured")
    # The only accepted inputs are startup-local trusted paths; a browser cannot
    # choose an executable, supply a prompt, or grant any training authority.
    with closing(_open(path,write=True)) as db,db:
        db.execute("BEGIN IMMEDIATE")
        rev,sha=_current(db)
        if rev!=revision or _record(db,revision) is not None:raise ValueError("idea changed or already discussed")
        raw=_desk_raw(db,sha)
        idea=_verified_intent(raw,"zh")
        if idea["state"]=="intent_paused":raise ValueError("resume the idea first")
        db.execute(SCHEMA)
        db.execute("INSERT INTO trialplot_discussion_v1 VALUES(?,?,'submitted',NULL,NULL)",(rev,sha))

    def finish(status,suggestion,outcome):
        with closing(_open(path,write=True)) as db,db:
            db.execute("UPDATE trialplot_discussion_v1 SET status=?,suggestion=?,outcome=? WHERE revision=? AND idea_sha256=? AND status='submitted'",
                       (status,suggestion,outcome,revision,sha))

    def work():
        try:
            # Do not even start a known obsolete request. A changed idea
            # while the child is running can never display that old note.
            with closing(_open(path,write=False)) as db:
                if _current(db)!=(revision,sha):
                    finish("unavailable",None,"context_unavailable");return
            out=discuss_local(raw,backend,model,language="zh",reply=partial(_local_reply,threads=threads))
            text,status=out["suggestion"],out["suggestion_status"]
            if (out["intent_sha256"]!=sha or status not in OUTCOMES or
                    out["training_permission"] or out["training_started"]):
                raise ValueError("invalid advisory result")
            finish("complete" if status=="suggestion_ready" and text else "unavailable",text if status=="suggestion_ready" else None,status)
        except (ValueError,OSError,TypeError,KeyError):
            finish("unavailable",None,"context_unavailable")
    try:threading.Thread(target=work,name="trialplot-local-discussion",daemon=True).start()
    except RuntimeError:finish("unavailable",None,"model_unavailable")


def configured_paths(backend,model,trust,threads):
    if backend is None and model is None and not trust:return None
    if backend is None or model is None or not trust or type(threads) is not int or not 1<=threads<=4:
        raise ValueError("configure both trusted local model paths and 1–4 threads")
    exe,weights=Path(backend).resolve(),Path(model).resolve()
    if not exe.is_file() or not weights.is_file():
        raise ValueError("choose existing trusted local model paths")
    return exe,weights,threads
