"""Local, ephemeral numerical measurement collection with native verification.

Original candidates remain with their owner. Only a selected worksheet and its
proof leave the local program on an explicit download; no model is fitted.
"""
import base64
import hashlib
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile,ZipInfo,ZIP_STORED,BadZipFile

from .private_csv import _columns,_roles,MAX_PRIVATE_CSV
from .numeric_run import _decode_json
from .numeric_measurement_plan import (ROLES,plan_numeric_measurements,export_measurement_sheet,
                                       import_measurement_sheet)

ZIP_LIMIT=3*1024**2
BODY_LIMIT=10*1024**2
ARCHIVE_FILES={"plan.json":65536,"measurements.csv":MAX_PRIVATE_CSV,
               "sheet-manifest.json":8192,"desk-receipt.json":8192,"README.md":8192}


def _sha(raw):return hashlib.sha256(raw).hexdigest()


def _decode(value,limit):
    if not isinstance(value,str) or not 1<=len(value)<=4*((limit+2)//3):
        raise ValueError("choose a bounded local file")
    try:raw=base64.b64decode(value,validate=True)
    except (ValueError,TypeError):raise ValueError("invalid file encoding") from None
    if not 1<=len(raw)<=limit:raise ValueError("local file exceeds its limit")
    return raw


def _json(value):
    return (json.dumps(value,ensure_ascii=False,sort_keys=True,separators=(",",":"))+"\n").encode()


def header(content):
    raw=_decode(content,MAX_PRIVATE_CSV)
    return {"columns":_columns(raw),"candidate_sha256":_sha(raw),"training_started":False}


def _prepare(raw,choices,root):
    if not isinstance(choices,dict) or set(choices)!={"roles","fit","validation","review","acquisition","inputs_confirmed","groups_confirmed"}:
        raise ValueError("choose roles, budgets and acquisition")
    if choices["inputs_confirmed"] is not True or choices["groups_confirmed"] is not True:
        raise ValueError("review available inputs and repeated sample grouping")
    cols=_columns(raw);roles=_roles("numeric-prediction",cols,choices["roles"])
    target=next(c for c in cols if roles[c]=="answer")
    features=[c for c in cols if roles[c]=="number"]
    group=next((c for c in cols if roles[c]=="group"),None)
    candidate=root/"candidate.csv";candidate.write_bytes(raw)
    draft=plan_numeric_measurements(candidate,target,features,group,17,choices["fit"],choices["validation"],
                                    choices["review"],acquisition=choices["acquisition"],snapshot=raw)
    encoded=_json(draft)
    if len(encoded)>65536:raise ValueError("oversized native plan")
    plan=root/"plan.json";plan.write_bytes(encoded)
    return candidate,plan,draft,encoded


def inspect(content,expected_sha,choices,goal_sha,*,export_sha=None):
    raw=_decode(content,MAX_PRIVATE_CSV)
    if _sha(raw)!=expected_sha:raise ValueError("candidate changed since header preview")
    with TemporaryDirectory(prefix="trialplot-web-measurement-") as td:
        root=Path(td);candidate,plan,draft,encoded=_prepare(raw,choices,root)
        plan_sha=_sha(encoded)
        result={"candidate_sha256":expected_sha,"plan_sha256":plan_sha,
                "candidate_records":draft["candidate_records"],"total_requested_answers":draft["total_requested_answers"],
                "partitions":{role:{k:v for k,v in draft["partitions"][role].items() if k!="record_locations"} for role in ROLES},
                "training_started":False}
        if export_sha is None:return result
        if export_sha!=plan_sha:raise ValueError("review the exact current proposal")
        out=root/"sheet";manifest=export_measurement_sheet(candidate,plan,out,confirmed_plan_sha256=plan_sha)
        sheet=(out/"measurements.csv").read_bytes();manifest_raw=(out/"sheet-manifest.json").read_bytes()
        if len(sheet)>MAX_PRIVATE_CSV or len(manifest_raw)>8192:raise ValueError("worksheet exceeds local size limits")
        if manifest["blank_sheet_sha256"]!=_sha(sheet):raise ValueError("worksheet changed")
        receipt=_json({"version":1,"goal_sha256":goal_sha,"candidate_sha256":expected_sha,
                       "plan_sha256":plan_sha,"blank_sheet_sha256":_sha(sheet)})
        guide=("Keep your unchanged original candidate CSV and this ZIP. Extract measurements.csv, fill only its recorded answer column with genuine measurements in consistent units. "
               "Keep record numbers, headings, order and input values unchanged. The worksheet omits unused columns, group IDs and fit/review roles. "
               "Return to TrialPlot, choose the original candidate, unchanged ZIP and filled worksheet; verify without fitting. Do not train by resplitting only filled rows. "
               "The worksheet contains private selected input values; review before sharing.\n").encode()
        buffer=io.BytesIO()
        with ZipFile(buffer,"w",compression=ZIP_STORED) as z:
            for name,value in (("plan.json",encoded),("measurements.csv",sheet),("sheet-manifest.json",manifest_raw),
                               ("desk-receipt.json",receipt),("README.md",guide)):
                z.writestr(ZipInfo(name),value)
        packed=buffer.getvalue()
        if len(packed)>ZIP_LIMIT:raise ValueError("portable worksheet exceeds local size limit")
        return {**result,"worksheet_sha256":_sha(sheet),"archive_sha256":_sha(packed),
                "archive_base64":base64.b64encode(packed).decode()}


def _archive(raw):
    try:
        with ZipFile(io.BytesIO(raw)) as z:
            if sorted(z.namelist())!=sorted(ARCHIVE_FILES):raise ValueError("select the unmodified TrialPlot worksheet ZIP")
            values={}
            for name,limit in ARCHIVE_FILES.items():
                entry=z.getinfo(name)
                if entry.compress_type!=ZIP_STORED or not 1<=entry.file_size<=limit or entry.compress_size!=entry.file_size:
                    raise ValueError("worksheet ZIP has an unexpected member")
                values[name]=z.read(entry)
            return values
    except (BadZipFile,RuntimeError,OSError):raise ValueError("worksheet ZIP cannot be read") from None


def check(content,archive_content,sheet_content,goal_sha):
    raw=_decode(content,MAX_PRIVATE_CSV);packed=_decode(archive_content,ZIP_LIMIT);filled=_decode(sheet_content,MAX_PRIVATE_CSV)
    contents=_archive(packed)
    receipt=_decode_json(contents["desk-receipt.json"],max_bytes=8192)
    expected={"version":1,"goal_sha256":goal_sha,"candidate_sha256":_sha(raw),
              "plan_sha256":_sha(contents["plan.json"]),"blank_sheet_sha256":_sha(contents["measurements.csv"])}
    if receipt!=expected or contents["desk-receipt.json"]!=_json(expected):
        raise ValueError("goal, original table or worksheet proof changed")
    with TemporaryDirectory(prefix="trialplot-web-measurement-check-") as td:
        root=Path(td);candidate=root/"candidate.csv";candidate.write_bytes(raw)
        plan=root/"plan.json";plan.write_bytes(contents["plan.json"])
        sheet=root/"filled.csv";sheet.write_bytes(filled)
        # Native replay checks split, budgets and exact original bytes. Verify
        # the archive's blank worksheet and manifest before importing anything.
        blank=root/"blank"
        export_measurement_sheet(candidate,plan,blank,confirmed_plan_sha256=expected["plan_sha256"])
        if ((blank/"measurements.csv").read_bytes()!=contents["measurements.csv"]
                or (blank/"sheet-manifest.json").read_bytes()!=contents["sheet-manifest.json"]):
            raise ValueError("original worksheet proof does not match native replay")
        report=import_measurement_sheet(candidate,plan,sheet,root/"checked",confirmed_plan_sha256=expected["plan_sha256"])
        checked=report["checked_answers"]
        return {k:checked[k] for k in ("state","candidate_csv_sha256","plan_sha256","answered_csv_sha256",
                "total_requested_answers","total_recorded_answers","total_missing_answers","partitions","training_started")}
