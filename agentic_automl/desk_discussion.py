"""Local advisory discussion bound to the exact saved idea; never a route decision."""
from contextlib import closing
import threading
from functools import partial
from pathlib import Path

from .discussion import discuss_local, _local_reply, _prompt, MAX_REPLY_BYTES
from .idea_revision import _open, _current, _desk_raw
from .handoff import _verified_intent

MAX_TURNS=3
MAX_USER_BYTES=1024
SCHEMA="""CREATE TABLE IF NOT EXISTS trialplot_discussion_v1 (
    revision TEXT PRIMARY KEY, idea_sha256 TEXT NOT NULL,
    status TEXT NOT NULL CHECK(status IN ('submitted','complete','unavailable')),
    suggestion TEXT, outcome TEXT
)"""
TURN_SCHEMA="""CREATE TABLE IF NOT EXISTS trialplot_discussion_turn_v1 (
    revision TEXT NOT NULL, turn INTEGER NOT NULL CHECK(turn BETWEEN 1 AND 3),
    idea_sha256 TEXT NOT NULL, user_text TEXT NOT NULL,
    status TEXT NOT NULL CHECK(status IN ('submitted','complete','unavailable')),
    suggestion TEXT, outcome TEXT, PRIMARY KEY(revision,turn)
)"""
GOAL_SCHEMA="""CREATE TABLE IF NOT EXISTS trialplot_discussion_goal_v1 (
    revision TEXT PRIMARY KEY, goal_sha256 TEXT NOT NULL,
    question TEXT NOT NULL
)"""
MAX_OWNER_NOTES=12
OUTCOMES={"suggestion_ready","model_unavailable","reply_incomplete","reply_unusable","extra_question_not_shown","context_unavailable","model_timed_out","backend_failed"}


def _exists(db,name):
    return db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name=?",(name,)).fetchone()


def _record(db,revision):
    if not _exists(db,"trialplot_discussion_v1"):return None
    return db.execute("SELECT idea_sha256,status,suggestion,outcome FROM trialplot_discussion_v1 WHERE revision=?",(revision,)).fetchone()


def _valid(row,sha):
    if row[0]!=sha or row[1] not in ("submitted","complete","unavailable"):
        raise ValueError("invalid advisory record")
    if (row[1]=="complete" and (row[3]!="suggestion_ready" or not isinstance(row[2],str)
            or not 1<=len(row[2].encode("utf-8"))<=MAX_REPLY_BYTES)):
        raise ValueError("invalid advisory text")
    if row[1]!="complete" and row[2] is not None:raise ValueError("invalid advisory status")


def _user_text(text):
    if (not isinstance(text,str) or not text.strip() or len(text.encode("utf-8"))>MAX_USER_BYTES
            or any(ord(c)<32 and c not in "\n\t" for c in text)):
        raise ValueError("write a short clarification in your own words")
    return text


def _turns(db,revision,sha):
    if not _exists(db,"trialplot_discussion_turn_v1"):return []
    rows=db.execute("SELECT turn,user_text,idea_sha256,status,suggestion,outcome FROM trialplot_discussion_turn_v1 WHERE revision=? ORDER BY turn LIMIT ?",
                    (revision,MAX_TURNS+1)).fetchall()
    if len(rows)>MAX_TURNS:raise ValueError("too many saved turns")
    out=[]
    for i,row in enumerate(rows,1):
        if row[0]!=i:raise ValueError("discussion history is inconsistent")
        _valid(row[2:],sha)
        if row[3]=="submitted" and i!=len(rows):raise ValueError("discussion sequence is inconsistent")
        out.append(dict(turn=i,user_text=_user_text(row[1]),state=row[3],suggestion=row[4],outcome=row[5]))
    return out


def _bind_goal(db,revision,idea):
    db.execute(GOAL_SCHEMA)
    db.execute("CREATE INDEX IF NOT EXISTS trialplot_discussion_goal_hash ON trialplot_discussion_goal_v1(goal_sha256)")
    q=(idea.get("question") or {}).get("question","原始想法")
    fields=(idea["goal_sha256"],q)
    db.execute("INSERT OR IGNORE INTO trialplot_discussion_goal_v1 VALUES(?,?,?)",(revision,*fields))
    saved=db.execute("SELECT goal_sha256,question FROM trialplot_discussion_goal_v1 WHERE revision=?",(revision,)).fetchone()
    if saved!=fields:raise ValueError("discussion goal changed")


def _owner_notes(db,revision,idea):
    if not _exists(db,"trialplot_discussion_goal_v1") or not _exists(db,"trialplot_discussion_turn_v1"):
        return dict(owner_notes=[],earlier_notes_exist=False)
    rows=db.execute("""SELECT g.question,t.user_text FROM trialplot_discussion_goal_v1 g
        JOIN trialplot_discussion_turn_v1 t ON t.revision=g.revision
        JOIN trialplot_discussion_v1 d ON d.revision=t.revision AND d.idea_sha256=t.idea_sha256
        WHERE g.goal_sha256=? AND g.revision<>?
        ORDER BY g.rowid DESC,t.turn DESC LIMIT ?""",
        (idea["goal_sha256"],revision,MAX_OWNER_NOTES+1)).fetchall()
    notes=[]
    for q,user in reversed(rows[:MAX_OWNER_NOTES]):
        if not isinstance(q,str) or not 1<=len(q.encode("utf-8"))<=512:raise ValueError("invalid historical note")
        notes.append(dict(question=q,user_text=_user_text(user)))
    return dict(owner_notes=notes,earlier_notes_exist=len(rows)>MAX_OWNER_NOTES)


def get_discussion(path,revision,configured):
    with closing(_open(path,write=False)) as db:
        db.execute("BEGIN")
        rev,sha=_current(db)
        if rev!=revision:raise ValueError("current idea changed")
        idea=_verified_intent(_desk_raw(db,sha),"zh")
        notes=_owner_notes(db,revision,idea)
        row=_record(db,revision)
        if row is None:return dict(configured=configured,state="not_requested",turns=[],max_turns=MAX_TURNS,**notes)
        _valid(row,sha)
        turns=_turns(db,revision,sha)
        if row[1]=="submitted" and turns:raise ValueError("discussion sequence is inconsistent")
        return dict(configured=configured,state=turns[-1]["state"] if turns else row[1],
                    base_state=row[1],suggestion=row[2],outcome=row[3],turns=turns,max_turns=MAX_TURNS,**notes)


def _run(path,revision,sha,raw,backend,model,threads,finish,turns=None):
    def work():
        try:
            # Do not start a known obsolete request. If the idea changes
            # during execution, the old result remains tied to its old revision.
            with closing(_open(path,write=False)) as db:
                if _current(db)!=(revision,sha):
                    finish("unavailable",None,"context_unavailable");return
            # A follow-up gets a smaller output budget, and a bounded longer
            # deadline for slow CPU prefill. No automatic retries.
            opts={"max_tokens":96,"timeout":150} if turns else {}
            out=discuss_local(raw,backend,model,language="zh",turns=turns,reply=partial(_local_reply,threads=threads,**opts))
            text,status=out["suggestion"],out["suggestion_status"]
            if (out["intent_sha256"]!=sha or status not in OUTCOMES or
                    out["training_permission"] or out["training_started"]):
                raise ValueError("invalid advisory result")
            finish("complete" if status=="suggestion_ready" and text else "unavailable",text if status=="suggestion_ready" else None,status)
        except (ValueError,OSError,TypeError,KeyError):
            finish("unavailable",None,"context_unavailable")
    try:threading.Thread(target=work,name="trialplot-local-discussion",daemon=True).start()
    except RuntimeError:finish("unavailable",None,"model_unavailable")


def submit_discussion(path, revision, backend, model, threads=2):
    if backend is None or model is None:raise ValueError("local discussion is not configured")
    with closing(_open(path,write=True)) as db,db:
        db.execute("BEGIN IMMEDIATE")
        rev,sha=_current(db)
        if rev!=revision or _record(db,revision) is not None:raise ValueError("idea changed or already discussed")
        raw=_desk_raw(db,sha)
        idea=_verified_intent(raw,"zh")
        if idea["state"]=="intent_paused":raise ValueError("resume the idea first")
        _bind_goal(db,rev,idea)
        db.execute(SCHEMA)
        db.execute("INSERT INTO trialplot_discussion_v1 VALUES(?,?,'submitted',NULL,NULL)",(rev,sha))

    def finish(status,suggestion,outcome):
        with closing(_open(path,write=True)) as db,db:
            db.execute("UPDATE trialplot_discussion_v1 SET status=?,suggestion=?,outcome=? WHERE revision=? AND idea_sha256=? AND status='submitted'",
                       (status,suggestion,outcome,revision,sha))
    _run(path,revision,sha,raw,backend,model,threads,finish)


def submit_discussion_reply(path,revision,expected_turn,text,backend,model,threads=2):
    if backend is None or model is None:raise ValueError("local discussion is not configured")
    text=_user_text(text)
    if type(expected_turn) is not int or not 0<=expected_turn<MAX_TURNS:raise ValueError("review the current discussion")
    with closing(_open(path,write=True)) as db,db:
        db.execute("BEGIN IMMEDIATE")
        rev,sha=_current(db)
        if rev!=revision:raise ValueError("current idea changed")
        raw=_desk_raw(db,sha);idea=_verified_intent(raw,"zh")
        if idea["state"]=="intent_paused":raise ValueError("resume the idea first")
        initial=_record(db,rev);prior=_turns(db,rev,sha)
        if initial:
            _valid(initial,sha)
            if initial[1]=="submitted":raise ValueError("previous note is still running")
        elif prior:raise ValueError("discussion history is inconsistent")
        if len(prior)!=expected_turn or (prior and prior[-1]["state"]=="submitted"):
            raise ValueError("discussion changed or previous note is still running")
        context=[]
        if initial and initial[2]:context.append({"advisory_note":initial[2]})
        for r in prior:
            context.append({"owner_text":r["user_text"],"advisory_note":r["suggestion"]})
        context.append({"owner_text":text})
        # Check bounded prompt before accepting the note, never silently remove
        # the person's words or earlier context to squeeze it into a window.
        _prompt(idea,"zh",turns=context)
        if initial is None:
            db.execute(SCHEMA)
            db.execute("INSERT INTO trialplot_discussion_v1 VALUES(?,?,'unavailable',NULL,'owner_started_dialogue')",(rev,sha))
        _bind_goal(db,rev,idea)
        turn=expected_turn+1
        db.execute(TURN_SCHEMA)
        db.execute("INSERT INTO trialplot_discussion_turn_v1 VALUES(?,?,?,?,'submitted',NULL,NULL)",(rev,turn,sha,text))

    def finish(status,suggestion,outcome):
        with closing(_open(path,write=True)) as db,db:
            db.execute("UPDATE trialplot_discussion_turn_v1 SET status=?,suggestion=?,outcome=? WHERE revision=? AND turn=? AND idea_sha256=? AND status='submitted'",
                       (status,suggestion,outcome,revision,turn,sha))
    _run(path,revision,sha,raw,backend,model,threads,finish,context)


def configured_paths(backend,model,trust,threads):
    if backend is None and model is None and not trust:return None
    if backend is None or model is None or not trust or type(threads) is not int or not 1<=threads<=4:
        raise ValueError("configure both trusted local model paths and 1–4 threads")
    exe,weights=Path(backend).resolve(),Path(model).resolve()
    if not exe.is_file() or not weights.is_file():
        raise ValueError("choose existing trusted local model paths")
    return exe,weights,threads
