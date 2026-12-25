"""Explicit source-review card attached to a saved local idea revision."""
from contextlib import closing
import hashlib
import json
import secrets
import sqlite3

from .handoff import _verified_intent
from .idea_revision import _current, _desk_raw, _has_desk, _hex_digest, _open
from .source_review import CHECKS, MAX_REVIEW_BYTES, draft_source_review, verified_source_review
from .public_data import candidate

SCHEMA = """CREATE TABLE IF NOT EXISTS trialplot_desk_source_v1 (
     singleton INTEGER PRIMARY KEY CHECK(singleton=1),
     idea_revision TEXT NOT NULL CHECK(length(idea_revision)=64),
     source_revision TEXT NOT NULL CHECK(length(source_revision)=64),
     draft_sha256 TEXT NOT NULL CHECK(length(draft_sha256)=64),
     draft BLOB NOT NULL
)"""
ROUTE_KIND={"table-classification":"table-classification",
            "numeric-prediction":"numeric-prediction",
            "one-step-forecast":"rolling-forecast"}


def _digest(raw):
    return hashlib.sha256(raw).hexdigest()


def _review_for_idea(idea, review):
    if (idea["state"]!="route_proposed" or review["goal"]!=idea["goal"]
            or ROUTE_KIND.get(idea["route"])!=review["source_candidate"]["kind"]):
        raise ValueError("source and current idea do not have the same reviewed answer type; keep discussing the original idea")


def _saved_source(db, idea_revision, idea):
    table=db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='trialplot_desk_source_v1'").fetchone()
    if not table:
        return None,False
    row=db.execute("SELECT idea_revision,source_revision,draft_sha256,length(draft),typeof(draft) "
                   "FROM trialplot_desk_source_v1 WHERE singleton=1").fetchone()
    if row is None:
        return None,False
    rev,token,digest,size,kind=row
    if not all(_hex_digest(v) for v in (rev,token,digest)):
        raise ValueError("saved source review has invalid revisions")
    if rev!=idea_revision:
        # Historical source text is not an active recommendation and
        # is not loaded for the new idea. A new selection replaces it.
        return None,True
    if kind!="blob" or type(size) is not int or not 1<=size<=MAX_REVIEW_BYTES:
        raise ValueError("saved source review has invalid size or contents")
    raw=db.execute("SELECT draft FROM trialplot_desk_source_v1 WHERE singleton=1").fetchone()[0]
    if _digest(raw)!=digest:
        raise ValueError("saved source review does not match its fingerprint")
    review=verified_source_review(raw)
    _review_for_idea(idea,review)
    return dict(source_revision=token,review_sha256=digest,review=review),False


def read_source_card(db, idea_revision, idea):
    card,earlier=_saved_source(db,idea_revision,idea)
    from .private_csv import read_private_card
    private=read_private_card(db,idea_revision,idea)
    if card and private:
        raise ValueError("more than one source is active")
    return {"current_source":card,"earlier_source_inactive":earlier,"private_source":private}


def save_desk_source(path, *, expected_revision, source, target,
                     expected_source_revision=None, expected_private_revision=None, inputs=None, answer=None,
                     evaluation=None, language="en"):
    """Store a source discussion, never download, confirm, or train.

    Every update compares both the idea and active source revisions. A
    changed selection cannot inherit the answers from another candidate.
    """
    if not _hex_digest(expected_revision) or (expected_source_revision is not None and
            not _hex_digest(expected_source_revision)) or (expected_private_revision is not None and not _hex_digest(expected_private_revision)):
        raise ValueError("review the current desk and source revisions first")
    choices=dict(inputs=inputs,answer=answer,evaluation=evaluation)
    c=candidate(source,target)
    try:
        with closing(_open(path,write=True)) as db, db:
            db.execute("BEGIN IMMEDIATE")
            revision,fingerprint=_current(db)
            if not _has_desk(db):
                raise ValueError("choose an explicitly saved research desk")
            if revision!=expected_revision:
                raise ValueError("idea changed; review its current revision")
            idea=_verified_intent(_desk_raw(db,fingerprint),language)
            if idea["state"]!="route_proposed" or ROUTE_KIND.get(idea["route"])!=c["kind"]:
                raise ValueError("source does not match the current proposed answer type; keep discussing the original idea")
            active,_=_saved_source(db,revision,idea)
            from .private_csv import read_private_card,deactivate_private
            private=read_private_card(db,revision,idea)
            if (private["private_revision"] if private else None)!=expected_private_revision:
                raise ValueError("a different local CSV is current; review it before choosing a public source")
            if private and active:raise ValueError("more than one source is active")
            if (active["source_revision"] if active else None)!=expected_source_revision:
                raise ValueError("source review changed; reopen the desk before replacing its discussion")
            if active and active["review"]["source_candidate"]["candidate_sha256"]==c["candidate_sha256"]:
                previous=active["review"]["choices"]
            else:
                previous=dict.fromkeys(CHECKS,"unknown")
            decided={key:previous[key] if value is None else value for key,value in choices.items()}
            review=draft_source_review(idea["goal"],source,target,**decided,language=language)
            raw=(json.dumps(review,ensure_ascii=False,sort_keys=True,separators=(",",":"))+"\n").encode()
            digest=_digest(raw)
            token=active["source_revision"] if active and active["review_sha256"]==digest else secrets.token_hex(32)
            if private:deactivate_private(db)
            db.execute(SCHEMA)
            db.execute("INSERT OR REPLACE INTO trialplot_desk_source_v1 VALUES(1,?,?,?,?)",
                       (revision,token,digest,raw))
        return dict(state="source_discussion_saved", revision=revision,
                    current_source=dict(source_revision=token,review_sha256=digest,review=review),
                    downloaded=False,training_started=False,training_permission=False)
    except sqlite3.Error:
        raise ValueError("could not save the source discussion; no preparation started") from None
