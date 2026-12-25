"""One explicitly accepted private CSV fit, using the native checked recipes."""
from contextlib import closing, contextmanager
from pathlib import Path
import tempfile
import threading

from .idea_revision import _open, _hex_digest
from .private_checks import _current, _row, _native, _encode, _checked_json
from .private_csv import _digest
from .web_run import _verified_model, _regular

SCHEMA="""CREATE TABLE IF NOT EXISTS trialplot_private_execution_v1 (
 plan_revision TEXT PRIMARY KEY, plan_sha256 TEXT NOT NULL,
 status TEXT NOT NULL CHECK(status IN ('submitted','failed','complete')),
 proof BLOB, proof_sha256 TEXT
)"""


def _execution(db, token):
    if token is None or not db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='trialplot_private_execution_v1'").fetchone():
        return None
    return db.execute("SELECT plan_sha256,status,proof,proof_sha256 FROM trialplot_private_execution_v1 WHERE plan_revision=?",(token,)).fetchone()


def _out(path, revision, private_revision, plan_revision):
    if not all(_hex_digest(x) for x in (revision,private_revision,plan_revision)):
        raise ValueError("invalid private trial tokens")
    path=Path(path).absolute()
    return path.parent/(path.name+".trialplot")/revision/private_revision/("private-trial-"+plan_revision)


def _inspect(out, saved):
    if out.is_symlink() or not out.is_dir():raise ValueError("missing local trial")
    for key in ("audit","plan"):
        raw=_regular(out/(key+".json"),256*1024)
        if _digest(raw)!=saved[key+"_sha256"]:raise ValueError("confirmed record differs")
    return _verified_model(out/"model",saved["plan"]["kind"],saved["plan"])


def current_execution(path,revision,private_revision,plan_revision,sha):
    with closing(_open(path,write=False)) as db:
        db.execute("BEGIN")
        rev,card,_=_current(db,revision,private_revision)
        saved=_row(db,rev,card)
        if not saved or saved["plan_revision"]!=plan_revision or saved["plan_sha256"]!=sha:
            raise ValueError("private proposal changed")
        row=_execution(db,plan_revision)
        if row is None:return None
        if row[0]!=sha:raise ValueError("execution record differs")
        if row[1]=="complete":
            proof,result=_inspect(_out(path,revision,private_revision,plan_revision),saved)
            if proof!=_checked_json(row[2],row[3]):raise ValueError("private model changed")
            return dict(state="run_complete",result=result)
        return dict(state="run_submitted" if row[1]=="submitted" else "run_not_verified")


def submit_private_run(path, revision, private_revision, audit_revision, plan_revision, sha):
    from .private_csv import _current_idea
    with closing(_open(path,write=True)) as db,db:
        db.execute("BEGIN IMMEDIATE")
        rev,card,raw=_current(db,revision,private_revision)
        saved=_row(db,rev,card)
        _,idea=_current_idea(db,revision)
        if (not saved or not saved["plan"] or saved["audit_revision"]!=audit_revision
                or saved["plan_revision"]!=plan_revision or saved["plan_sha256"]!=sha
                or _execution(db,plan_revision) is not None):
            raise ValueError("review the current unsubmitted proposal")
        out=_out(path,rev,private_revision,plan_revision)
        if out.exists() or out.is_symlink():raise ValueError("output already exists")
        db.execute(SCHEMA)
        db.execute("INSERT INTO trialplot_private_execution_v1 VALUES(?,?,'submitted',NULL,NULL)",(plan_revision,sha))

    def check(db):
        now,latest,current_raw=_current(db,revision,private_revision)
        if latest!=card or current_raw!=raw or _row(db,now,latest)!=saved:
            raise ValueError("private selection changed")
        row=_execution(db,plan_revision)
        if row is None or row[:2]!=(sha,"submitted"):raise ValueError("execution changed")

    @contextmanager
    def guard():
        with closing(_open(path,write=True)) as db:
            db.execute("BEGIN IMMEDIATE")
            try:
                check(db)
                yield
            finally:db.rollback()

    def finish(status,proof=None):
        encoded=_encode(proof) if proof is not None else None
        with closing(_open(path,write=True)) as db,db:
            db.execute("UPDATE trialplot_private_execution_v1 SET status=?,proof=?,proof_sha256=? WHERE plan_revision=? AND plan_sha256=? AND status='submitted'",
                       (status,encoded,_digest(encoded) if encoded else None,plan_revision,sha))

    def work():
        try:
            from .core import new_run,run
            from .options import ESTIMATORS
            audit=saved["audit"];plan=saved["plan"];n=audit["native"]
            if _native(card,raw,audit["choices"])!=n:raise ValueError("native check changed")
            with tempfile.TemporaryDirectory(prefix="trialplot-private-fit-") as td:
                csv=Path(td)/"data.csv";csv.write_bytes(raw)
                draft=Path(td)/"native.json";draft.write_bytes(_encode(n))
                with new_run(out,publish_guard=guard) as tmp:
                    with closing(_open(path,write=False)) as db:
                        db.execute("BEGIN");check(db)
                    inner=tmp/"model"
                    roles=card["roles"];budget=plan["training"]
                    if card["kind"]=="table-classification":
                        batch=max(min(50,budget),(budget+30)//31)
                        run(idea["goal"],None,csv,next(k for k,v in roles.items() if v=="answer"),inner,
                            budget,batch,17,"critic",tuple(ESTIMATORS),planner="reviewed private CSV trial",
                            group_column=next((k for k,v in roles.items() if v=="group"),None),
                            categorical_columns=[k for k in card["columns"] if roles[k]=="category"],
                            ignored_columns=[k for k in card["columns"] if roles[k]=="ignore"],
                            expected_csv_sha256=n["csv_snapshot_sha256"],expected_split_sha256=n["csv_split_sha256"],
                            expected_schema_sha256=n["csv_schema_sha256"])
                    elif card["kind"]=="text-classification":
                        from .private_checks import _text_plan
                        from .text_run import run_text
                        native,total=_text_plan(card,raw,n,plan["choices"])
                        if native!=plan["native"] or total!=budget:raise ValueError("text proposal changed")
                        draft.write_bytes(_encode(native))
                        run_text(csv,draft,inner,plan["choices"]["training_per_category"])
                    elif card["kind"]=="numeric-prediction":
                        from .numeric_run import run_numeric
                        run_numeric(csv,draft,budget,inner)
                    else:
                        from .forecast_run import run_forecast
                        run_forecast(csv,draft,inner)
                    for key in ("audit","plan"):
                        (tmp/(key+".json")).write_bytes(_encode(saved[key]))
                    proof,_=_inspect(tmp,saved)
                finish("complete",proof)
        except Exception:
            # Raw user cells and diagnostic text never enter the browser or log.
            finish("failed")
    try:threading.Thread(target=work,name="trialplot-private-fit",daemon=True).start()
    except RuntimeError:finish("failed")
