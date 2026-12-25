"""Owner-written success conditions, frozen before choosing a source.

These conditions never select a model, affect a split, authorize training,
or go into a portable model. Only verified final-review metrics may be compared.
"""
from contextlib import closing
from decimal import Decimal
import hashlib
import json
import math
import re
import secrets

from .handoff import _verified_intent
from .idea_revision import _current,_desk_raw,_has_desk,_hex_digest,_open
from .private_csv import KINDS
from .numeric_run import _decode_json

SCHEMA="""CREATE TABLE IF NOT EXISTS trialplot_success_v1 (
 singleton INTEGER PRIMARY KEY CHECK(singleton=1),
 idea_revision TEXT NOT NULL,
 token TEXT NOT NULL,
 content_sha256 TEXT NOT NULL,
 content BLOB NOT NULL
)"""
MAX_BYTES=8192
CLASSIFICATION={"table-classification","text-classification"}


def _checked(route,note,target):
    if route not in KINDS or not isinstance(note,str) or len(note)>1000 or len(note.encode("utf-8"))>4000:
        raise ValueError("record a short owner-written condition for the supported idea")
    if any(ord(c)<32 and c not in "\n\t" for c in note) or "\x7f" in note:
        raise ValueError("condition contains invalid control characters")
    metric="balanced_accuracy_percent" if route in CLASSIFICATION else "mae"
    if target is not None:
        if not isinstance(target,str) or len(target)>24 or not re.fullmatch(r"[0-9]+(?:\.[0-9]{1,6})?",target):
            raise ValueError("use an explicit nonnegative decimal")
        n=Decimal(target)
        if n> (Decimal(100) if metric=="balanced_accuracy_percent" else Decimal("1000000000000")):
            raise ValueError("condition threshold outside supported range")
        target=format(n.normalize(),"f")
    return {"route":route,"note":note,"metric":metric,"target":target}


def _encode(value):
    raw=(json.dumps(value,ensure_ascii=False,sort_keys=True,separators=(",",":"))+"\n").encode()
    if len(raw)>MAX_BYTES:raise ValueError("condition is too large")
    return raw


def _saved(db,revision,idea):
    if not db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='trialplot_success_v1'").fetchone():
        return None
    row=db.execute("SELECT idea_revision,token,content_sha256,length(content),typeof(content) FROM trialplot_success_v1 WHERE singleton=1").fetchone()
    if row is None:return None
    rev,token,sha,size,kind=row
    if not all(_hex_digest(x) for x in (rev,token,sha)):
        raise ValueError("invalid condition pointer")
    if rev!=revision:return None
    if kind!="blob" or type(size) is not int or not 1<=size<=MAX_BYTES:
        raise ValueError("invalid saved condition size")
    raw=db.execute("SELECT content FROM trialplot_success_v1 WHERE singleton=1").fetchone()[0]
    if hashlib.sha256(raw).hexdigest()!=sha:
        raise ValueError("saved condition fingerprint changed")
    value=_decode_json(raw,max_bytes=MAX_BYTES)
    if not isinstance(value,dict) or set(value)!={"route","note","metric","target"}:
        raise ValueError("invalid saved condition content")
    checked=_checked(idea["route"],value["note"],value["target"])
    if value!=checked or raw!=_encode(checked):
        raise ValueError("saved condition belongs to a different idea")
    return {"state":"saved","token":token,"sha256":sha,**checked}


def read_conditions(path,revision,idea):
    with closing(_open(path,write=False)) as db:
        db.execute("BEGIN")
        rev,fingerprint=_current(db)
        if rev!=revision or not _has_desk(db) or _verified_intent(_desk_raw(db,fingerprint),"zh")!=idea:
            raise ValueError("current idea changed")
        return _saved(db,rev,idea)


def save_conditions(path,revision,previous,note,target):
    if previous is not None and not _hex_digest(previous):
        raise ValueError("review the exact previous condition")
    with closing(_open(path,write=True)) as db,db:
        db.execute("BEGIN IMMEDIATE")
        rev,fingerprint=_current(db)
        if rev!=revision or not _has_desk(db):raise ValueError("review the current idea")
        idea=_verified_intent(_desk_raw(db,fingerprint),"zh")
        if idea["state"]!="route_proposed":raise ValueError("agree on the idea's answer first")
        from .desk_source import _saved_source
        from .private_csv import _snapshot
        public,_=_saved_source(db,rev,idea)
        private,_=_snapshot(db,rev,idea)
        if public or private:raise ValueError("conditions are frozen when a source is chosen")
        prior=_saved(db,rev,idea)
        if (prior["token"] if prior else None)!=previous:
            raise ValueError("condition has changed; review it first")
        value=_checked(idea["route"],note,target)
        raw=_encode(value);sha=hashlib.sha256(raw).hexdigest()
        db.execute(SCHEMA)
        db.execute("INSERT OR REPLACE INTO trialplot_success_v1 VALUES(1,?,?,?,?)",
                   (rev,secrets.token_hex(32),sha,raw))


def compare_conditions(condition,result,kind):
    """No score selection, no guessed metrics; compare the verified held-out result."""
    if not condition or condition.get("state")!="saved" or condition.get("target") is None:
        return None
    if KINDS.get(condition["route"])!=kind:
        return {"state":"not_verified"}
    try:
        classification=condition["metric"]=="balanced_accuracy_percent"
        metric=result["metrics"]["balanced_accuracy" if classification else "mae"]
        if type(metric) not in (int,float) or not math.isfinite(metric) or metric<0 or (classification and metric>1):
            raise ValueError("invalid final-review metric")
        actual=Decimal(str(metric))*(100 if classification else 1)
        goal=Decimal(condition["target"])
        passed=actual>=goal if classification else actual<=goal
        return {"state":"met" if passed else "not_met","target":condition["target"],
                "actual":format(actual.normalize(),"f"),"metric":condition["metric"]}
    except (ValueError,TypeError,KeyError,ArithmeticError):
        return {"state":"not_verified"}
