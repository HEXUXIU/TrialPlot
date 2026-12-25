"""Prepare only a currently reviewed fixed public source; never fit a model."""
from contextlib import closing, contextmanager
import sqlite3

from .desk_source import _saved_source
from .handoff import _verified_intent
from .idea_revision import _current, _desk_raw, _has_desk, _hex_digest, _open
from .source_review import verified_source_review
from .public_data import prepare_public_data


def _ready(db, idea_revision, source_revision):
    current, fingerprint = _current(db)
    if not _has_desk(db) or current!=idea_revision:
        raise ValueError("idea changed; reopen the desk and review the current idea")
    idea=_verified_intent(_desk_raw(db,fingerprint),"en")
    card,_=_saved_source(db,current,idea)
    if card is None or card["source_revision"]!=source_revision:
        raise ValueError("source review changed; reopen the desk before preparing")
    raw=db.execute("SELECT draft FROM trialplot_desk_source_v1 WHERE singleton=1").fetchone()[0]
    review=verified_source_review(raw,require_ready=True)
    return raw,review


def prepare_desk_public_data(path, output, *, confirmed_revision, confirmed_source_revision,
                             allow_public_data=False, source_file=None, download=None):
    """An explicit, current desk confirmation authorizes only preparation.

    Revalidate the same two revision tokens after acquisition/conversion
    and hold the cooperating writers' lock only during local publication.
    A transfer may already have completed if the person changes the idea;
    no output is then published for the superseded selection.
    """
    if not all(_hex_digest(v) for v in (confirmed_revision,confirmed_source_revision)):
        raise ValueError("confirm the exact current idea and source revisions")
    if type(allow_public_data) is not bool or allow_public_data==(source_file is not None):
        raise ValueError("choose either explicit public download or a matching local source file")
    try:
        with closing(_open(path,write=False)) as db:
            db.execute("BEGIN")
            raw,review=_ready(db,confirmed_revision,confirmed_source_revision)
            db.rollback()

        @contextmanager
        def publish_guard():
            # A read-only validation inside a short writer-lock transaction
            # serializes the final rename with local desk edits. No database
            # changes are committed by this operation.
            with closing(_open(path,write=True)) as db:
                db.execute("BEGIN IMMEDIATE")
                try:
                    latest,_=_ready(db,confirmed_revision,confirmed_source_revision)
                    if latest!=raw:
                        raise ValueError("source discussion changed during preparation; no output published")
                    yield
                finally:
                    db.rollback()

        c=review["source_candidate"]
        kwargs={} if download is None else {"download":download}
        result=prepare_public_data(c["source"],c["answer_column"],output,
                  confirmed_candidate_sha256=c["candidate_sha256"],
                  allow_public_data=allow_public_data,source_file=source_file,
                  review_raw=raw,publish_guard=publish_guard,**kwargs)
        return {**result,"desk_revision":confirmed_revision,
                "desk_source_revision":confirmed_source_revision,
                "training_permission":False}
    except sqlite3.Error:
        raise ValueError("could not verify current desk; no new preparation is authorized") from None
