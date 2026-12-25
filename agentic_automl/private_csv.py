"""One local owner-selected CSV snapshot and explicit column-role discussion.

The saved desk is a trusted private local SQLite file, not an upload service.
Neither a header preview nor a role decision reads data rows for training.
"""
from contextlib import closing
import csv
import hashlib
import io
import json
import secrets

from .csv_header import _header_lines, _validated_columns
from .handoff import _verified_intent
from .idea_revision import _current, _desk_raw, _has_desk, _hex_digest, _open

MAX_PRIVATE_CSV=2*1024*1024
MAX_ROLE_BYTES=64*1024
SCHEMA="""CREATE TABLE IF NOT EXISTS trialplot_private_csv_v1 (
 singleton INTEGER PRIMARY KEY CHECK(singleton=1),
 idea_revision TEXT NOT NULL,
 private_revision TEXT NOT NULL,
 csv_sha256 TEXT NOT NULL,
 snapshot BLOB NOT NULL,
 roles BLOB,
 roles_sha256 TEXT,
 active INTEGER NOT NULL CHECK(active IN (0,1))
)"""
KINDS={"table-classification":"table-classification","numeric-prediction":"numeric-prediction",
       "one-step-forecast":"rolling-forecast","text-classification":"text-classification"}


def _digest(raw):return hashlib.sha256(raw).hexdigest()


def _columns(raw):
    if not isinstance(raw,bytes) or not 1<=len(raw)<=MAX_PRIVATE_CSV:
        raise ValueError("choose a local UTF-8 CSV up to 2 MiB")
    try:
        cols=_validated_columns(next(csv.reader(_header_lines(io.BytesIO(raw)),strict=True),None))
    except (csv.Error,UnicodeDecodeError) as exc:
        raise ValueError("review the quoted UTF-8 CSV header") from exc
    if len(cols)>64 or any(len(x)>256 or "\x00" in x for x in cols):
        raise ValueError("this local preview supports up to 64 columns, each up to 256 characters")
    return cols


def _exists(db):
    return db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='trialplot_private_csv_v1'").fetchone() is not None


def _roles(kind,cols,roles):
    if not isinstance(roles,dict) or set(roles)!=set(cols):
        raise ValueError("choose one role for every column")
    allowed={"answer","ignore"}
    if kind=="rolling-forecast":allowed.add("time")
    elif kind=="text-classification":allowed.update(("text","source"))
    else:
        allowed.update(("number","group"))
        if kind=="table-classification":allowed.add("category")
    if any(not isinstance(v,str) or v not in allowed for v in roles.values()):
        raise ValueError("one or more column roles do not match the reviewed idea")
    count=lambda v:sum(x==v for x in roles.values())
    if count("answer")!=1:
        raise ValueError("choose exactly one answer column")
    if kind=="rolling-forecast":
        if count("time")!=1:raise ValueError("choose exactly one time column")
    elif kind=="text-classification":
        if count("text")!=1 or count("source")>1:raise ValueError("choose exactly one text input and optionally one collection source")
    elif count("number")+count("category")<1 or count("group")>1 or count("category")>4:
        raise ValueError("choose at least one input, no more than one grouping and four categorical inputs")
    return {k:roles[k] for k in cols}


def _snapshot(db,revision,idea):
    if not _exists(db):return None,None
    row=db.execute("SELECT idea_revision,private_revision,csv_sha256,length(snapshot),typeof(snapshot),length(roles),typeof(roles),roles_sha256,active FROM trialplot_private_csv_v1 WHERE singleton=1").fetchone()
    if row is None:return None,None
    rev,token,digest,size,kind,rsize,rtype,role_digest,active=row
    if not all(_hex_digest(x) for x in (rev,token,digest)) or active not in (0,1):
        raise ValueError("the local CSV pointer is invalid")
    if not active or rev!=revision:return None,None
    route=KINDS.get(idea.get("route"))
    if idea.get("state")!="route_proposed" or route is None:
        raise ValueError("the current idea does not match the local table")
    if kind!="blob" or type(size) is not int or not 1<=size<=MAX_PRIVATE_CSV:
        raise ValueError("the stored local CSV exceeds its allowed size")
    if (rtype=="null" and role_digest is not None) or (rtype!="null" and (rtype!="blob" or type(rsize) is not int or not 1<=rsize<=MAX_ROLE_BYTES or not _hex_digest(role_digest))):
        raise ValueError("saved column roles are invalid")
    raw,saved=db.execute("SELECT snapshot,roles FROM trialplot_private_csv_v1 WHERE singleton=1").fetchone()
    if _digest(raw)!=digest:raise ValueError("the stored local CSV changed")
    cols=_columns(raw)
    roles=None
    if saved is not None:
        if _digest(saved)!=role_digest:raise ValueError("saved column roles changed")
        # Reject duplicate JSON keys rather than silently replacing a decision.
        from .numeric_run import _decode_json
        roles=_roles(route,cols,_decode_json(saved,max_bytes=MAX_ROLE_BYTES))
    return dict(private_revision=token,csv_sha256=digest,bytes=size,columns=cols,kind=route,
                roles=roles,roles_sha256=role_digest,state="roles_saved_not_checked" if roles else "header_saved_not_checked"),raw


def read_private_card(db,revision,idea):
    card,_=_snapshot(db,revision,idea)
    if card is not None:
        from .private_checks import read_private_trial
        try:card["trial"]=read_private_trial(db,revision,card)
        except (ValueError,TypeError,KeyError):
            card["trial"]={"state":"audit_needs_review"}
    return card


def deactivate_private(db):
    if _exists(db):db.execute("UPDATE trialplot_private_csv_v1 SET active=0 WHERE singleton=1")


def _current_idea(db,expected):
    revision,fingerprint=_current(db)
    if revision!=expected or not _has_desk(db):
        raise ValueError("review the current idea")
    idea=_verified_intent(_desk_raw(db,fingerprint),"zh")
    if idea["state"]!="route_proposed" or idea["route"] not in KINDS:
        raise ValueError("finish discussing a supported table, text or time-series idea first")
    return revision,idea


def store_private_csv(path,*,expected_revision,expected_source_revision,expected_private_revision,raw):
    # Read only the header, but save the exact user-selected byte snapshot.
    _columns(raw)
    from .desk_source import _saved_source
    with closing(_open(path,write=True)) as db,db:
        db.execute("BEGIN IMMEDIATE")
        rev,idea=_current_idea(db,expected_revision)
        active,_=_saved_source(db,rev,idea)
        old,_=_snapshot(db,rev,idea)
        if (active["source_revision"] if active else None)!=expected_source_revision or (
                old["private_revision"] if old else None)!=expected_private_revision:
            raise ValueError("the current source changed")
        # Switching to one's own file invalidates a public source's current
        # authorization, including any in-flight guarded publication.
        if active:
            db.execute("DELETE FROM trialplot_desk_source_v1 WHERE singleton=1")
        db.execute(SCHEMA)
        db.execute("INSERT OR REPLACE INTO trialplot_private_csv_v1 VALUES(1,?,?,?,?,NULL,NULL,1)",
                   (rev,secrets.token_hex(32),_digest(raw),raw))


def save_private_roles(path,*,expected_revision,expected_private_revision,roles,inputs_confirmed,groups_confirmed):
    if inputs_confirmed is not True or groups_confirmed is not True:
        raise ValueError("explicitly review input availability and evaluation grouping")
    from .desk_source import _saved_source
    with closing(_open(path,write=True)) as db,db:
        db.execute("BEGIN IMMEDIATE")
        rev,idea=_current_idea(db,expected_revision)
        old,_=_snapshot(db,rev,idea)
        active,_=_saved_source(db,rev,idea)
        if active or old is None or old["private_revision"]!=expected_private_revision:
            raise ValueError("the local file or its roles changed")
        checked=_roles(old["kind"],old["columns"],roles)
        raw=(json.dumps(checked,ensure_ascii=False,separators=(",",":"))+"\n").encode()
        if len(raw)>MAX_ROLE_BYTES:raise ValueError("saved roles exceed size limit")
        # Each explicit decision gets a fresh CAS token, including A->B->A.
        db.execute("UPDATE trialplot_private_csv_v1 SET private_revision=?,roles=?,roles_sha256=? WHERE singleton=1",
                   (secrets.token_hex(32),raw,_digest(raw)))
