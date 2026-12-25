"""Local, single-idea current pointer. No model inference or authorization store."""
from contextlib import closing
import hashlib
import os
from pathlib import Path
import secrets
import sqlite3
import stat

from .handoff import MAX_INTENT_BYTES, _read_intent, _verified_intent, prepare_handoff

SCHEMA = """
CREATE TABLE trialplot_idea_v1 (
    singleton INTEGER PRIMARY KEY CHECK(singleton=1),
    revision TEXT NOT NULL CHECK(length(revision)=64),
    draft_sha256 TEXT NOT NULL CHECK(length(draft_sha256)=64)
)
"""


def _hex_digest(value):
    return isinstance(value, str) and len(value)==64 and all(c in "0123456789abcdef" for c in value)


def _open(path, *, write):
    path = Path(path)
    # Explicitly selected, trusted local state; never silently create when
    # opening an existing pointer, and reject non-regular inputs.
    if not stat.S_ISREG(path.lstat().st_mode):
        raise ValueError("choose the regular local idea state file")
    return sqlite3.connect(path.absolute().as_uri()+("?mode=rw" if write else "?mode=ro"),
                           uri=True, timeout=5)


def _current(db):
    rows = db.execute("SELECT revision,draft_sha256 FROM trialplot_idea_v1 WHERE singleton=1").fetchall()
    if len(rows)!=1 or not all(_hex_digest(value) for value in rows[0]):
        raise ValueError("local idea state is invalid; do not reuse an old confirmation")
    return tuple(rows[0])


def _snapshot(raw):
    _verified_intent(raw,"en")
    return hashlib.sha256(raw).hexdigest()


def _has_desk(db):
    return db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='trialplot_desk_v1'").fetchone() is not None


def _desk_raw(db, fingerprint):
    row = db.execute("SELECT length(draft), typeof(draft) FROM trialplot_desk_v1 WHERE singleton=1").fetchone()
    if row is None or row[1]!="blob" or type(row[0]) is not int or not 1<=row[0]<=MAX_INTENT_BYTES:
        raise ValueError("saved desk draft is missing or invalid")
    raw = db.execute("SELECT draft FROM trialplot_desk_v1 WHERE singleton=1").fetchone()[0]
    if _snapshot(raw)!=fingerprint:
        raise ValueError("saved desk draft does not match the current revision")
    return raw


def record_revision(path, raw, *, create=False, expected_revision=None, save_draft=False):
    """Create or compare-and-swap a current draft fingerprint.

    An identical current snapshot is a no-op. A -> B -> A instead gets a
    new token, so confirmation issued for the first A is no longer current.
    """
    fingerprint = _snapshot(raw)
    if type(save_draft) is not bool or type(create) is not bool or (create and expected_revision is not None) or (
            not create and not _hex_digest(expected_revision)):
        raise ValueError("create a new idea state or specify its current revision")
    try:
        if create:
            # Never overwrite an existing path. Goal text is stored only in desk mode.
            fd = os.open(path, os.O_WRONLY|os.O_CREAT|os.O_EXCL, 0o600)
            os.close(fd)
        with closing(_open(path,write=True)) as db, db:
            db.execute("BEGIN IMMEDIATE")
            if create:
                db.execute(SCHEMA)
                revision = secrets.token_hex(32)
                db.execute("INSERT INTO trialplot_idea_v1 VALUES(1,?,?)",(revision,fingerprint))
                if save_draft:
                    db.execute("CREATE TABLE trialplot_desk_v1 (singleton INTEGER PRIMARY KEY CHECK(singleton=1), draft BLOB NOT NULL)")
                    db.execute("INSERT INTO trialplot_desk_v1 VALUES(1,?)",(raw,))
                changed = True
            else:
                old, old_fingerprint = _current(db)
                if _has_desk(db)!=save_draft:
                    raise ValueError("choose the matching saved desk or fingerprint-only idea mode")
                if expected_revision!=old:
                    raise ValueError("idea changed; review its current revision before replacing it")
                if save_draft:
                    _desk_raw(db,old_fingerprint)
                changed = fingerprint!=old_fingerprint
                revision = secrets.token_hex(32) if changed else old
                if changed:
                    db.execute("UPDATE trialplot_idea_v1 SET revision=?,draft_sha256=? WHERE singleton=1",
                               (revision,fingerprint))
                    if save_draft:
                        db.execute("UPDATE trialplot_desk_v1 SET draft=? WHERE singleton=1",(raw,))
    except sqlite3.Error:
        raise ValueError("could not record the local idea state; no earlier confirmation is assumed") from None
    return dict(state="revision_recorded", revision=revision, draft_sha256=fingerprint,
                changed=changed, training_started=False, training_permission=False)


def current_handoff(path, raw, confirmed_revision=None, *, language="en", environment=None, snapshot_revision=None):
    fingerprint = _snapshot(raw)
    if language not in ("en","zh"):
        raise ValueError("choose en or zh")
    try:
        with closing(_open(path,write=False)) as db:
            revision, current_fingerprint = _current(db)
        def stale(revision, current_fingerprint, *, checked=False):
            # Do not expose the superseded route or infer a new approval.
            return dict(state="idea_changed",revision=revision,intent_sha256=current_fingerprint,
                        route=None, question=None, next_read_only_check=None,
                        environment_checked=checked, environment=None, training_started=False,
                        training_permission=False,sample_review_required=True,
                        message=("想法已更新，之前的确认不再适用。等你核对当前版本。" if language=="zh"
                                 else "The idea has changed. Review the current version when ready."))
        if (fingerprint!=current_fingerprint or (confirmed_revision is not None and confirmed_revision!=revision)
                or (snapshot_revision is not None and snapshot_revision!=revision)):
            return stale(revision,current_fingerprint)
        kwargs={} if environment is None else {"environment":environment}
        report=prepare_handoff(raw,fingerprint if confirmed_revision is not None else None,
                               language=language,**kwargs)
        # The diagnostic is read-only; avoid holding a database transaction
        # across it. Detect any concurrent committed change before returning.
        with closing(_open(path,write=False)) as db:
            latest, latest_fingerprint = _current(db)
        if (latest,latest_fingerprint)!=(revision,current_fingerprint):
            # The diagnostic may have already run. Never advertise the
            # superseded next step or pretend it did not occur.
            return stale(latest,latest_fingerprint,checked=report["environment_checked"])
        report["revision"]=revision
        return report
    except sqlite3.Error:
        raise ValueError("could not read the local idea state; review the current idea") from None


def record_revision_from_file(path, draft_path, *, create=False, expected_revision=None):
    return record_revision(path,_read_intent(draft_path),create=create,expected_revision=expected_revision)


def current_handoff_from_file(path, draft_path, confirmed_revision=None, *, language="en"):
    return current_handoff(path,_read_intent(draft_path),confirmed_revision,language=language)


def save_desk_from_file(path, draft_path, *, create=False, expected_revision=None):
    """Explicit opt-in: store the current full idea, not just its fingerprint."""
    return record_revision(path,_read_intent(draft_path),create=create,
                           expected_revision=expected_revision,save_draft=True)


def open_desk(path, confirmed_revision=None, *, language="en", environment=None):
    """Resume an explicitly saved local draft; no file lookup or training."""
    if language not in ("en","zh"):
        raise ValueError("choose en or zh")
    try:
        with closing(_open(path,write=False)) as db:
            db.execute("BEGIN")
            revision,fingerprint=_current(db)
            if not _has_desk(db):
                raise ValueError("choose a saved desk; fingerprint-only idea state does not store the original text")
            raw=_desk_raw(db,fingerprint)
            idea=_verified_intent(raw,language)
            from .desk_source import read_source_card
            source_card=read_source_card(db,revision,idea)
            db.rollback()
        report=current_handoff(path,raw,confirmed_revision,language=language,
                               environment=environment,snapshot_revision=revision)
        # A superseding revision must not return a stale original idea or
        # suggest its old route, even if a diagnostic had already run.
        report["idea"]=None if report["state"]=="idea_changed" else idea
        if report["state"]=="idea_changed":
            report.update(current_source=None,earlier_source_inactive=False,private_source=None)
        else:
            # The source review can change separately during a diagnostic.
            # Report the latest card only if the same idea is still current.
            with closing(_open(path,write=False)) as db:
                db.execute("BEGIN")
                if _current(db)==(revision,fingerprint):
                    source_card=read_source_card(db,revision,idea)
                else:
                    source_card=None
                db.rollback()
            if source_card is None:
                stale=current_handoff(path,raw,language=language,snapshot_revision=revision)
                stale["environment_checked"]=report["environment_checked"]
                stale.update(idea=None,current_source=None,earlier_source_inactive=False,private_source=None)
                return stale
            report.update(source_card)
        return report
    except sqlite3.Error:
        raise ValueError("could not reopen the saved desk; no training started") from None
