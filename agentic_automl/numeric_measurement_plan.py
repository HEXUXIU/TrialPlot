"""Separate future numerical observations into explicit finite answer budgets."""
import csv
import hashlib
import io
import json
import random
from itertools import zip_longest

from .numeric_trial import _numeric_roles, _read_numeric_table, _split_numeric_groups, _digest, _numeric_schema, _number, _review_limits
from .csv_header import MAX_CSV_BYTES, _csv_records
from .bounded_io import read_bounded
from .numeric_run import _decode_json, _same_json

MAX_TOTAL_ANSWERS = 200
MAX_IMPORT_SHEETS = 8
ROLES = ("fit", "validation", "review")
MINIMUMS = (8, 4, 4)


def plan_numeric_measurements(path,target,features,group,seed,fit_answers,validation_answers,review_answers,*,acquisition,snapshot=None,
                              max_mean_absolute_error=None,max_absolute_error=None):
    """Read only a wholly unanswered local candidate table; no fitting or writes."""
    limits=_review_limits(max_mean_absolute_error,max_absolute_error)
    features,roles=_numeric_roles(target,features,group)
    if type(seed) is not int or not 0<=seed<2**32:
        raise ValueError("seed must be between 0 and 4294967295")
    budgets=(fit_answers,validation_answers,review_answers)
    if any(type(n) is not int or n<minimum for n,minimum in zip(budgets,MINIMUMS)):
        raise ValueError("choose at least 8 fitting, 4 validation and 4 review answers")
    if sum(budgets)>MAX_TOTAL_ANSWERS:
        raise ValueError("choose at most 200 total new numerical answers")
    if acquisition not in ("uniform","representative"):
        raise ValueError("choose uniform or representative fitting acquisition explicitly")
    lines=[]
    digest,cols,x,_,groups=_read_numeric_table(path,target,features,group,roles,
                                             record_lines=lines,require_blank_target=True,snapshot=snapshot)
    split,parts=_split_numeric_groups(groups,len(x),group,seed)
    if any(n>len(part) for n,part in zip(budgets,split)):
        raise ValueError("a requested answer budget exceeds its reserved partition; review the budget or groups")
    selected=[sorted(random.Random(seed).sample(part,n)) for part,n in zip(split,budgets)]
    if acquisition=="representative":
        import numpy as np
        from threadpoolctl import threadpool_limits
        from .representative import representative_training_rows
        with threadpool_limits(limits=1):
            selected[0]=representative_training_rows(np.asarray(x,dtype=float),split[0],budgets[0],seed)
    # Every group belongs to exactly one reserved partition. Locations
    # are data-record positions in the exact supplied original bytes.
    group_by_row={row:i for i,members in enumerate(groups.values()) for row in members}
    sections={}
    for name,part,reserved,indices in zip(ROLES,split,parts,selected):
        sections[name]={"reserved_records":len(part),
                        "reserved_groups":len(reserved) if group is not None else None,
                        "requested_answers":len(indices),
                        "requested_groups":len({group_by_row[i] for i in indices}) if group is not None else None,
                        "record_locations":[{"data_record":i+1,"starting_file_line":lines[i]} for i in indices]}
    result={"state":"numeric_measurements_proposed_not_started","plan_version":1,
            "candidate_csv_sha256":digest,"schema_sha256":_numeric_schema(target,features,group,False),
            "reserved_split_sha256":_digest(split),"target_column":target,
            "feature_columns":features,"group_column":group,"seed":seed,
            "acquisition":acquisition,"candidate_records":len(x),"unused_column_count":len(cols)-len(roles),
            "total_requested_answers":sum(budgets),"partitions":sections,
            "training_started":False,
            "note":("All proposed answers are still missing. These are suggestions for separate fitting, selection "
                    "and review measurements, not collected data or an accuracy promise. Keep original units and "
                    "sample groups; keep review answers away from model selection. Locations refer to this exact "
                    "candidate CSV. A separate verified partial-answer runner is needed before training; do not "
                    "resplit only the filled rows with the ordinary complete-table workflow. No data or file changed.")}
    if limits:
        result["review_limits"]=limits
    if len(json.dumps(result,indent=2,ensure_ascii=False).encode("utf-8"))+1>65536:
        raise ValueError("measurement plan exceeds 64 KiB; choose shorter column names")
    return result


def _local_snapshot(path,limit,message):
    if not path.is_file():
        raise ValueError("use a local regular file")
    with path.open("rb") as f:
        return read_bounded(f,limit,message)


def _checked_measurement_plan(candidate,plan_path):
    """Return the verified original candidate bytes, replayed plan and exact plan SHA."""
    plan_bytes=_local_snapshot(plan_path,65536,"measurement plan exceeds 64 KiB")
    plan=_decode_json(plan_bytes)
    if (plan.get("state")!="numeric_measurements_proposed_not_started"
            or type(plan.get("plan_version")) is not int or plan["plan_version"]!=1
            or not isinstance(plan.get("target_column"),str)
            or not isinstance(plan.get("feature_columns"),list)
            or not all(isinstance(c,str) for c in plan["feature_columns"])
            or "group_column" not in plan
            or (plan["group_column"] is not None and not isinstance(plan["group_column"],str))
            or not isinstance(plan.get("partitions"),dict)
            or set(plan["partitions"])!=set(ROLES)
            or not all(isinstance(plan["partitions"][k],dict) for k in ROLES)):
        raise ValueError("use the original local numeric measurement plan")
    raw=_local_snapshot(candidate,MAX_CSV_BYTES,"candidate CSV exceeds the local file size limit")
    candidate_sha=hashlib.sha256(raw).hexdigest()
    if plan.get("candidate_csv_sha256")!=candidate_sha:
        raise ValueError("candidate CSV changed since the measurement plan; review a fresh plan")
    budgets=[plan["partitions"][k].get("requested_answers") for k in ROLES]
    limits=plan.get("review_limits",{})
    if not isinstance(limits,dict) or set(limits)-{"mae","max_absolute_error"}:
        raise ValueError("use the measurement plan's known review error limits")
    replay=plan_numeric_measurements(candidate,plan["target_column"],plan["feature_columns"],
                                     plan["group_column"],plan.get("seed"),*budgets,
                                     acquisition=plan.get("acquisition"),snapshot=raw,
                                     max_mean_absolute_error=limits.get("mae"),
                                     max_absolute_error=limits.get("max_absolute_error"))
    if not _same_json(replay,plan):
        raise ValueError("measurement plan does not match the original local suggestions; review it again")
    return raw,replay,hashlib.sha256(plan_bytes).hexdigest()


def checked_measurement_answers(candidate,answered,plan_path):
    """Recompute plan and compare exact snapshots; don't expose any answer values.

    The private in-memory return supports the explicit partial-answer runner.
    Public callers receive the report only. No model is fitted.
    """
    raw,replay,plan_sha=_checked_measurement_plan(candidate,plan_path)
    changed=_local_snapshot(answered,MAX_CSV_BYTES,"answered CSV exceeds the local file size limit")
    return _check_answered_snapshot(raw,replay,plan_sha,changed)


def _answer_copy_rows(raw,changed,target_column):
    """Align decoded CSV records, allowing only answer cells to differ."""
    with (io.TextIOWrapper(io.BytesIO(raw),newline="",encoding="utf-8-sig") as left,
          io.TextIOWrapper(io.BytesIO(changed),newline="",encoding="utf-8-sig") as right):
        before,after=_csv_records(left),_csv_records(right)
        _,h1=next(before,(1,None));_,h2=next(after,(1,None))
        if h1!=h2:
            raise ValueError("answered copy has different column names or order")
        target=h1.index(target_column)
        for n,pair in enumerate(zip_longest(before,after),1):
            a,b=pair
            if a is None or b is None:
                raise ValueError("answered copy has a different number of data records")
            _,row=a;line,copy=b
            if len(row)!=len(copy):
                raise ValueError(f"answered record {n}: wrong field count")
            if row[:target]!=copy[:target] or row[target+1:]!=copy[target+1:]:
                raise ValueError(f"answered record {n}: a non-answer field changed; return to the original copy")
            yield n,line,row,copy,target


def _check_answered_snapshot(raw,replay,plan_sha,changed):
    candidate_sha=replay["candidate_csv_sha256"]
    budgets=[replay["partitions"][k]["requested_answers"] for k in ROLES]
    requested={r["data_record"]:name for name in ROLES
               for r in replay["partitions"][name]["record_locations"]}
    status={k:{"requested_answers":budgets[i],"recorded_answers":0,"missing_record_numbers":[]}
            for i,k in enumerate(ROLES)}
    for n,line,row,copy,target in _answer_copy_rows(raw,changed,replay["target_column"]):
        role=requested.get(n);value=copy[target].strip()
        if role is None:
            if value:
                raise ValueError(f"answered record {n}: answer outside the reviewed measurement plan")
        elif not value:
            status[role]["missing_record_numbers"].append(n)
        else:
            _number(value,line,target,"numerical answer")
            status[role]["recorded_answers"]+=1
    recorded=sum(v["recorded_answers"] for v in status.values())
    total=replay["total_requested_answers"]
    result={"state":"numeric_measurements_checked" if recorded==total else "numeric_measurements_incomplete",
            "candidate_csv_sha256":candidate_sha,"plan_sha256":plan_sha,
            "answered_csv_sha256":hashlib.sha256(changed).hexdigest(),
            "reserved_split_sha256":replay["reserved_split_sha256"],
            "total_requested_answers":total,"total_recorded_answers":recorded,
            "total_missing_answers":total-recorded,"partitions":status,"training_started":False,
            "note":("No answer values, group identifiers or input values are listed. Only the exact reviewed "
                    "locations may be filled; keep the remaining cells blank. Completeness is not correctness, "
                    "independence, or permission to train. No model was fitted or file changed. "
                    "Use a separate explicit training step only after reviewing the fingerprints.")}
    if "review_limits" in replay:
        result["review_limits"]=replay["review_limits"]
    return result,replay,changed


def check_measurement_answers(candidate,answered,plan_path):
    return checked_measurement_answers(candidate,answered,plan_path)[0]

def _fit_measured_roles(fit,validation,review,seed):
    """Train on only fit answers, choose on validation, then score review."""
    from .numeric_run import fit_menu, metrics
    import numpy as np
    from threadpoolctl import threadpool_limits
    x, y = zip(*(fit+validation))
    x, y = np.asarray(x,dtype=float), np.asarray(y,dtype=float)
    acquired=np.arange(len(fit))
    selection=np.arange(len(fit),len(fit)+len(validation))
    try:
        with threadpool_limits(limits=1):
            selected, reference, scores, name=fit_menu(x,y,acquired,selection,seed)
            rx,ry=zip(*review)
            rx=np.asarray(rx,dtype=float)
            review_score=metrics(ry,selected.predict(rx),profile=True)
            baseline_score=metrics(ry,reference.predict(rx),profile=True)
    except FloatingPointError:
        raise ValueError("numerical fitting overflowed; review measurement units") from None
    return selected,scores,name,review_score,baseline_score


def run_measurement_model(candidate, answered, plan_path, output, *,
                          confirmed_plan_sha256, confirmed_answered_sha256):
    """Fit only the named answer roles; never repartition filled records."""
    from .core import validate_new_run_path
    from .numeric_run import _export_numeric, _acceptance
    validate_new_run_path(output)
    checked, plan, snapshot = checked_measurement_answers(candidate, answered, plan_path)
    for supplied, field in ((confirmed_plan_sha256, "plan_sha256"),
                            (confirmed_answered_sha256, "answered_csv_sha256")):
        if supplied != checked[field]:
            raise ValueError("confirmed measurement plan or answered copy changed; review the latest check before training")
    if checked["total_missing_answers"]:
        raise ValueError("some requested answers are still missing; keep the draft until all three roles are complete")
    # Parse the same verified bytes, not an independently reopened file.
    # Review answers are deliberately not included in the fit/selection arrays.
    requested={r["data_record"]:role for role in ROLES
               for r in plan["partitions"][role]["record_locations"]}
    role_rows={k:{} for k in ROLES}
    with io.TextIOWrapper(io.BytesIO(snapshot),newline="",encoding="utf-8-sig") as stream:
        records=_csv_records(stream)
        _, header=next(records)
        indices=[header.index(c) for c in plan["feature_columns"]]
        target=header.index(plan["target_column"])
        for n,(line,row) in enumerate(records,1):
            role=requested.get(n)
            if role is not None:
                role_rows[role][n]=([_number(row[j],line,j,"measurement") for j in indices],
                                    _number(row[target],line,target,"numerical answer"))

    def rows(role):
        return [role_rows[role][r["data_record"]]
                for r in plan["partitions"][role]["record_locations"]]
    import numpy as np
    fit,validation,review=(rows(k) for k in ROLES)
    selected,scores,name,review_score,baseline_score=_fit_measured_roles(fit,validation,review,plan["seed"])
    report={"state":"numeric_measurement_model_exported",
            "plan":plan, "checked_answers":checked,
            "training_labels":len(fit), "validation_labels":len(validation),
            "review_labels":len(review), "selected_model":name, "validation":scores,
            "review":review_score,"median_reference_review":baseline_score,
            "review_beats_median_mae":review_score["mae"]<baseline_score["mae"],
            "note":("Only explicitly requested, supplied answers entered this trial. No unrequested "
                    "labels, resplitting, new measurement, retry or upload. Selection used fitting and "
                    "validation only; the fixed median reference and selected model were scored on "
                    "reserved review answers. Small review sets and known groups are not proof of "
                    "independence or future quality. split.npz stores zero-based original candidate "
                    "positions for the three answered roles, not positions in a compact training array. "
                    "Use predict-numeric for trusted local inference. For separate review and comparison, "
                    "use the full original unanswered candidate CSV as the pool.")}
    if "review_limits" in plan:
        report["review_acceptance"]=_acceptance(
            review_score,plan["review_limits"],
            "Limits agreed in the measurement plan, checked on the reserved review after selection. "
            "Missing a limit still exports the model and report. No automatic retry, change or extra "
            "measurement; meeting limits does not certify future quality.")
    positions={role:np.array([r["data_record"]-1 for r in plan["partitions"][role]["record_locations"]],dtype=np.int64)
               for role in ROLES}
    _export_numeric(output,selected,plan,report,acquired=positions["fit"],
                    validation=positions["validation"],review=positions["review"])
    return report

def _measurement_sheet_parts(raw,plan):
    """Keep only named numeric measurements, in original record order.

    Group IDs, ignored columns and all unrequested records stay in the
    original table. Headers have a fixed prefix (never spreadsheet formula
    prefixes); copied values have already passed finite-number validation.
    Roles are deliberately omitted from the working sheet to avoid changing
    how a measurement is taken based on its evaluation role.
    """
    expected={r["data_record"] for role in ROLES
              for r in plan["partitions"][role]["record_locations"]}
    columns=["data_record",*["measurement: "+c for c in plan["feature_columns"]],
             "recorded answer: "+plan["target_column"]]
    result=[]
    with io.TextIOWrapper(io.BytesIO(raw),newline="",encoding="utf-8-sig") as stream:
        records=_csv_records(stream)
        _,header=next(records)
        indices=[header.index(c) for c in plan["feature_columns"]]
        for n,(_,row) in enumerate(records,1):
            if n in expected:
                result.append([str(n),*[row[j] for j in indices],""])
    if len(result)!=len(expected):
        raise ValueError("measurement sheet cannot locate every planned record")
    return columns,result


def export_measurement_sheet(candidate,plan_path,output,*,confirmed_plan_sha256):
    """Export a private, minimal local worksheet; no training or collection."""
    from .core import new_run,validate_new_run_path
    validate_new_run_path(output)
    raw,plan,sha=_checked_measurement_plan(candidate,plan_path)
    if confirmed_plan_sha256!=sha:
        raise ValueError("measurement plan changed; review the current plan before exporting the sheet")
    columns,rows=_measurement_sheet_parts(raw,plan)
    sheet=_worksheet_bytes(columns,rows)
    if len(sheet)>MAX_CSV_BYTES:
        raise ValueError("measurement sheet exceeds the local CSV size limit")
    receipt={"state":"numeric_measurement_sheet_exported","sheet_version":1,
             "candidate_csv_sha256":plan["candidate_csv_sha256"],"plan_sha256":sha,
             "blank_sheet_sha256":hashlib.sha256(sheet).hexdigest(),
             "sheet_file":"measurements.csv","candidate_records":plan["candidate_records"],
             "requested_answers":len(rows),"training_started":False,
             "note":("Fill only the recorded answer column; do not change record numbers, headings or "
                     "measurement values. The private sheet omits group IDs, unused columns, review roles "
                     "and unrequested records. Data record numbers refer to the unchanged original CSV. "
                     "Keep original plan and candidate table. No measurement was collected and no model "
                     "was fitted. A separate verified import is required; this is not a training CSV.")}
    with new_run(output) as tmp:
        (tmp/"measurements.csv").write_bytes(sheet)
        (tmp/"sheet-manifest.json").write_text(json.dumps(receipt,ensure_ascii=False,indent=2)+"\n")
    return receipt



def _worksheet_bytes(columns,rows):
    buffer=io.StringIO(newline="")
    writer=csv.writer(buffer,lineterminator="\r\n")
    writer.writerow(columns)
    writer.writerows(rows)
    return buffer.getvalue().encode("utf-8")


def _read_sheet_answers(sheet,columns,rows):
    answers={}
    with io.TextIOWrapper(io.BytesIO(sheet),newline="",encoding="utf-8-sig") as stream:
        records=_csv_records(stream)
        _,header=next(records,(1,None))
        if header!=columns:
            raise ValueError("worksheet headings changed; use the original worksheet headings")
        for expected,record in zip_longest(rows,records):
            if expected is None or record is None:
                raise ValueError("worksheet must contain exactly the requested records")
            line,actual=record
            if len(actual)!=len(expected) or actual[:-1]!=expected[:-1]:
                raise ValueError(f"worksheet record starting at line {line}: record number or measurement changed; keep original order and values")
            if actual[-1].strip():
                _number(actual[-1],line,len(columns)-1,"numerical answer")
                answers[int(expected[0])]=actual[-1]
    return answers


def _collect_sheet_answers(sheet_paths,columns,rows):
    """Merge compatible exact snapshots, rejecting conflicting answers."""
    answers={}
    identical_overlap=set()
    sources={}
    for sheet_file in sheet_paths:
        sheet=_local_snapshot(sheet_file,MAX_CSV_BYTES,"measurement sheet exceeds the local CSV size limit")
        digest=hashlib.sha256(sheet).hexdigest()
        if digest in sources:
            continue  # Identical byte snapshots add no new evidence.
        recorded=_read_sheet_answers(sheet,columns,rows)
        sources[digest]=len(recorded)
        for n,value in recorded.items():
            if n in answers:
                if value!=answers[n]:
                    raise ValueError(f"worksheet answers disagree at original data record {n}; "
                                     "review the conflicting cells; no answer chosen or output created")
                identical_overlap.add(n)
            else:
                answers[n]=value
    return answers,sources,identical_overlap


def _restore_sheet_answers(raw,plan,answers):
    # Only a nonblank, checked answer changes the original decoded fields.
    # Leave every other cell (including blank target whitespace) intact.
    buffer=io.StringIO(newline="")
    writer=csv.writer(buffer,lineterminator="\r\n")
    with io.TextIOWrapper(io.BytesIO(raw),newline="",encoding="utf-8-sig") as stream:
        records=_csv_records(stream)
        _,header=next(records)
        target=header.index(plan["target_column"])
        writer.writerow(header)
        for n,(_,row) in enumerate(records,1):
            if n in answers:
                row[target]=answers[n]
            writer.writerow(row)
    changed=buffer.getvalue().encode("utf-8")
    if len(changed)>MAX_CSV_BYTES:
        raise ValueError("answered CSV exceeds the local file size limit")
    return changed


def import_measurement_sheet(candidate,plan_path,sheet_path,output,*,confirmed_plan_sha256,additional_sheets=()):
    """Restore only verified finite answers to a new private full-size copy."""
    from .core import new_run,validate_new_run_path
    validate_new_run_path(output)
    if not isinstance(additional_sheets,(list,tuple)) or len(additional_sheets)>=MAX_IMPORT_SHEETS:
        raise ValueError("choose at most eight worksheets for the same original plan")
    raw,plan,sha=_checked_measurement_plan(candidate,plan_path)
    if confirmed_plan_sha256!=sha:
        raise ValueError("measurement plan changed; review the current plan before importing the sheet")
    columns,rows=_measurement_sheet_parts(raw,plan)
    answers,sources,identical_overlap=_collect_sheet_answers((sheet_path,*additional_sheets),columns,rows)
    changed=_restore_sheet_answers(raw,plan,answers)
    checked,_,_=_check_answered_snapshot(raw,plan,sha,changed)
    receipt={"state":"numeric_measurement_sheet_imported","sheet_version":1,
             "filled_sheet_sha256":next(iter(sources)),
             "blank_sheet_sha256":hashlib.sha256(_worksheet_bytes(columns,rows)).hexdigest(),
             "answered_file":"answered.csv","checked_answers":checked,"training_started":False,
             "note":("Only answers from the verified worksheet were transferred. The new private copy "
                     "includes the original candidate fields; CSV quoting or encoding may be normalized. "
                     "The original files stay unchanged. Review the answer counts and fingerprints before "
                     "any separate training step. No model was fitted.")}
    if additional_sheets:
        merged=_worksheet_bytes(columns,([*row[:-1],answers.get(int(row[0]),"")] for row in rows))
        if len(merged)>MAX_CSV_BYTES:
            raise ValueError("merged worksheet exceeds the local CSV size limit")
        # The same compatible snapshots produce the same result regardless
        # of their order. Repeated input bytes do not inflate agreement.
        receipt.pop("filled_sheet_sha256")
        receipt.update(state="numeric_measurement_sheets_imported",
                       supplied_sheet_count=1+len(additional_sheets),
                       unique_source_sheets=[{"sheet_sha256":h,"recorded_answers":sources[h]}
                                             for h in sorted(sources)],
                       identical_overlap_records=len(identical_overlap),
                       merged_sheet_file="merged-measurements.csv",
                       merged_sheet_sha256=hashlib.sha256(merged).hexdigest(),
                       note=("Nonblank answers from compatible worksheets were combined. Blanks never "
                             "erase a recorded answer; identical decoded answer strings agree, different "
                             "strings require review. Repeated identical sheet bytes add no evidence. "
                             "The private full candidate copy includes original fields. Keep original "
                             "files; no model was fitted. Review the answer counts before training."))
    with new_run(output) as tmp:
        if additional_sheets:
            (tmp/"merged-measurements.csv").write_bytes(merged)
        (tmp/"answered.csv").write_bytes(changed)
        (tmp/"import-manifest.json").write_text(json.dumps(receipt,ensure_ascii=False,indent=2)+"\n")
    return receipt
