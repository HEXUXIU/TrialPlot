"""Supplemental measurement planning, copy verification and explicit local fitting."""
import hashlib
import io
import json
import random
from collections import Counter

from .numeric_trial import _numeric_roles, _read_numeric_table, _digest, _numeric_schema, _number
from .numeric_measurement_plan import (MAX_TOTAL_ANSWERS, ROLES, _local_snapshot, _answer_copy_rows,
                                       _measurement_sheet_parts, _worksheet_bytes, _collect_sheet_answers,
                                       _restore_sheet_answers, MAX_IMPORT_SHEETS, _fit_measured_roles)
from .csv_header import MAX_CSV_BYTES, _csv_records
from .numeric_run import _decode_json, _same_json


def _reserve_two_groups(sizes, validation, review):
    """Exact minimum reserved-row count for disjoint group capacities.

    Each group can stay available for fitting or be assigned wholly to
    validation or review. State is the two capped requested capacities.
    For equal-sized groups only ceil(validation/size)+ceil(review/size)
    representatives are needed: any additional such group in a feasible
    assignment is redundant for its role and strictly increases its cost.
    """
    used=Counter()
    # value: total reserved rows, validation indices, review indices
    states={(0,0):(0,(),())}
    for i,size in enumerate(sizes):
        limit=(validation+size-1)//size+(review+size-1)//size
        if used[size]>=limit:
            continue
        used[size]+=1
        next_states=states.copy()
        for (a,b),(cost,va,rb) in states.items():
            c=cost+size
            if a<validation:
                target=(min(a+size,validation),b)
                if target not in next_states or c<next_states[target][0]:
                    next_states[target]=(c,va+(i,),rb)
            if b<review:
                target=(a,min(b+size,review))
                if target not in next_states or c<next_states[target][0]:
                    next_states[target]=(c,va,rb+(i,))
        states=next_states
        if states.get((validation,review),(None,))[0]==validation+review:
            break  # Exact lower bound: no allocation can reserve fewer rows.
    if (validation,review) not in states:
        return None
    _,va,rb=states[validation,review]
    return va,rb


def plan_numeric_supplement(path,target,features,group,seed,fit_new,validation_new,review_new,*,use_existing_for_fit,snapshot=None):
    """Plan new answers without calling any recorded answer independent review."""
    if use_existing_for_fit is not True:
        raise ValueError("explicitly agree that existing answers are for fitting only")
    if type(seed) is not int or not 0<=seed<2**32:
        raise ValueError("seed must be between 0 and 4294967295")
    budgets=(fit_new,validation_new,review_new)
    if any(type(n) is not int or n<minimum for n,minimum in zip(budgets,(0,4,4))):
        raise ValueError("choose nonnegative new fitting answers and at least four each for selection and review")
    if sum(budgets)>MAX_TOTAL_ANSWERS:
        raise ValueError("choose at most 200 total new numerical answers")
    features,roles=_numeric_roles(target,features,group)
    lines=[]
    sha,cols,x,y,groups=_read_numeric_table(path,target,features,group,roles,
                                            allow_missing_target=True,record_lines=lines,snapshot=snapshot)
    recorded=[i for i,v in enumerate(y) if v is not None]
    if not 0<len(recorded)<len(x):
        raise ValueError("this supplemental design needs both recorded and blank answers; use the complete or blank-table workflow otherwise")
    if len(recorded)+fit_new<8:
        raise ValueError("existing plus new fitting answers must total at least eight")
    if sum(budgets)>len(x)-len(recorded):
        raise ValueError("new answer budget exceeds blank records")
    # Existing answers and every record in their sample groups stay on
    # the potential fitting side. Never inspect answer magnitude to
    # choose partitions; the only label-side information is presence.
    blank_groups=[rows for rows in groups.values() if all(y[i] is None for i in rows)]
    random.Random(seed).shuffle(blank_groups)
    reserved=_reserve_two_groups([len(rows) for rows in blank_groups],validation_new,review_new)
    if reserved is None:
        raise ValueError("no disjoint wholly unanswered groups can satisfy the requested selection and review budgets")
    selected_groups=[[blank_groups[i] for i in ids] for ids in reserved]
    selection,review=(sorted(i for rows in part for i in rows) for part in selected_groups)
    held=set(selection)|set(review)
    fit=[i for i in range(len(x)) if i not in held]
    available_fit=[i for i in fit if y[i] is None]
    if len(available_fit)<fit_new:
        raise ValueError("requested new fitting answers do not fit after minimum disjoint selection and review reservation")
    # Only requested rows need new answers. The rest of each reserved
    # group remains excluded from fitting in this proposed design.
    pools=(available_fit,selection,review)
    selected=[sorted(random.Random(seed).sample(part,n)) for part,n in zip(pools,budgets)]
    group_by_row={i:j for j,rows in enumerate(groups.values()) for i in rows}
    sections={}
    for name,part,available,requested in zip(ROLES,(fit,selection,review),pools,selected):
        sections[name]={"reserved_records":len(part),
                        "reserved_groups":len({group_by_row[i] for i in part}) if group is not None else None,
                        "available_blank_records":len(available),
                        "requested_new_answers":len(requested),
                        "record_locations":[{"data_record":i+1,"starting_file_line":lines[i]} for i in requested]}
    report={"state":"numeric_supplement_proposed_not_started","plan_version":1,
            "mixed_csv_sha256":sha,"schema_sha256":_numeric_schema(target,features,group,False),
            "reserved_split_sha256":_digest((fit,selection,review)),
            "existing_fit_records_sha256":_digest(recorded),
            "target_column":target,"feature_columns":features,"group_column":group,"seed":seed,
            "candidate_records":len(x),"existing_answers_for_fit":len(recorded),
            "total_requested_new_answers":sum(budgets),"total_proposed_fit_answers":len(recorded)+fit_new,
            "wholly_blank_groups":len(blank_groups) if group is not None else None,
            "minimum_reserved_selection_review_rows":len(held),
            "unused_column_count":len(cols)-len(roles),"partitions":sections,
            "training_started":False,
            "note":("All previously recorded answers are proposed for fitting only, never selection or review. "
                    "Wholly blank groups are reserved disjointly for new selection and review answers, "
                    "minimizing their combined reserved row count, not expected error. If no group is named, "
                    "each row is its own group; confirm independence separately. Uniform choices and "
                    "original record locations are tied to the exact mixed CSV. Lack of an answer "
                    "does not prove it has never been inspected. Use only the dedicated supplemental "
                    "worksheet and answer-checking tools. This proposal itself authorizes neither collection nor fitting. "
                    "No answers, model or files changed. "
                    "Do not use the ordinary all-blank or complete-table runner for this design.")}
    if len(json.dumps(report,indent=2,ensure_ascii=False).encode("utf-8"))+1>65536:
        raise ValueError("supplemental plan exceeds 64 KiB; choose shorter column names")
    return report

def _checked_supplement_plan(original,plan_path):
    """Replay the reviewed supplemental design against the original mixed snapshot."""
    plan_bytes=_local_snapshot(plan_path,65536,"supplemental plan exceeds 64 KiB")
    plan=_decode_json(plan_bytes)
    if (plan.get("state")!="numeric_supplement_proposed_not_started"
            or type(plan.get("plan_version")) is not int or plan["plan_version"]!=1
            or not isinstance(plan.get("target_column"),str)
            or not isinstance(plan.get("feature_columns"),list)
            or not all(isinstance(c,str) for c in plan["feature_columns"])
            or "group_column" not in plan
            or (plan["group_column"] is not None and not isinstance(plan["group_column"],str))
            or not isinstance(plan.get("partitions"),dict)
            or set(plan["partitions"])!=set(ROLES)
            or not all(isinstance(plan["partitions"][k],dict) for k in ROLES)):
        raise ValueError("use the original local supplemental measurement plan")
    raw=_local_snapshot(original,MAX_CSV_BYTES,"original mixed CSV exceeds the local file size limit")
    if plan.get("mixed_csv_sha256")!=hashlib.sha256(raw).hexdigest():
        raise ValueError("original mixed CSV changed since the supplemental plan; review a fresh plan")
    budgets=[plan["partitions"][k].get("requested_new_answers") for k in ROLES]
    replay=plan_numeric_supplement(original,plan["target_column"],plan["feature_columns"],
                                   plan["group_column"],plan.get("seed"),*budgets,
                                   use_existing_for_fit=True,snapshot=raw)
    # Older version-1 plans had the same executable fields, but the note
    # predates worksheet support. Replay only that exact known wording.
    old_note=replay["note"].replace(
        "Use only the dedicated supplemental worksheet and answer-checking tools. This proposal itself authorizes neither collection nor fitting. ",
        "This proposal has no compatible supplemental worksheet or training runner yet. ")
    if plan.get("note")==old_note:
        replay["note"]=old_note
    if not _same_json(replay,plan):
        raise ValueError("supplemental plan does not match the original local suggestions; review it again")
    return raw,replay,hashlib.sha256(plan_bytes).hexdigest()


def _check_supplement_snapshot(raw,replay,plan_sha,changed):
    """Check new answers while preserving every previously recorded answer."""
    requested={r["data_record"]:name for name in ROLES
               for r in replay["partitions"][name]["record_locations"]}
    status={k:{"requested_new_answers":replay["partitions"][k]["requested_new_answers"],
               "recorded_new_answers":0,"missing_record_numbers":[],
               "prior_answers":replay["existing_answers_for_fit"] if k=="fit" else 0}
            for k in ROLES}
    preserved=0
    for n,line,row,copy,target in _answer_copy_rows(raw,changed,replay["target_column"]):
        old=row[target];new=copy[target];role=requested.get(n)
        if old.strip():
            if new!=old or role is not None:
                raise ValueError(f"answered record {n}: previously recorded answer must remain unchanged")
            preserved+=1
        elif role is None:
            if new!=old:
                raise ValueError(f"answered record {n}: cell outside the reviewed supplemental plan changed")
        elif not new.strip():
            status[role]["missing_record_numbers"].append(n)
        else:
            _number(new.strip(),line,target,"new numerical answer")
            status[role]["recorded_new_answers"]+=1
    if preserved!=replay["existing_answers_for_fit"]:
        raise ValueError("original recorded answer count differs from the supplemental plan")
    recorded=sum(v["recorded_new_answers"] for v in status.values())
    total=replay["total_requested_new_answers"]
    return {"state":"numeric_supplement_checked" if recorded==total else "numeric_supplement_incomplete",
            "mixed_csv_sha256":replay["mixed_csv_sha256"],"plan_sha256":plan_sha,
            "answered_csv_sha256":hashlib.sha256(changed).hexdigest(),
            "reserved_split_sha256":replay["reserved_split_sha256"],
            "preserved_existing_fit_answers":preserved,
            "total_requested_new_answers":total,"total_recorded_new_answers":recorded,
            "total_missing_new_answers":total-recorded,"partitions":status,
            "training_started":False,
            "note":("Previously recorded answers and unrequested cells must remain unchanged. "
                    "Only requested new answers may be added; no values are listed. "
                    "Completeness is not correctness or proof of independent evidence. "
                    "No model was fitted or file changed; use a separate explicit training step only after reviewing the fingerprints.")}


def check_supplement_answers(original,answered,plan_path):
    raw,replay,plan_sha=_checked_supplement_plan(original,plan_path)
    changed=_local_snapshot(answered,MAX_CSV_BYTES,"answered CSV exceeds the local file size limit")
    return _check_supplement_snapshot(raw,replay,plan_sha,changed)

def export_supplement_sheet(original,plan_path,output,*,confirmed_plan_sha256):
    """Export only the supplemental plan's new measurements."""
    from .core import new_run,validate_new_run_path
    validate_new_run_path(output)
    raw,plan,sha=_checked_supplement_plan(original,plan_path)
    if confirmed_plan_sha256!=sha:
        raise ValueError("supplemental plan changed; review it before exporting a worksheet")
    columns,rows=_measurement_sheet_parts(raw,plan)
    sheet=_worksheet_bytes(columns,rows)
    if len(sheet)>MAX_CSV_BYTES:
        raise ValueError("supplemental worksheet exceeds the local CSV size limit")
    receipt={"state":"numeric_supplement_sheet_exported","sheet_version":1,
             "mixed_csv_sha256":plan["mixed_csv_sha256"],"plan_sha256":sha,
             "blank_sheet_sha256":hashlib.sha256(sheet).hexdigest(),
             "sheet_file":"measurements.csv","preserved_existing_fit_answers":plan["existing_answers_for_fit"],
             "requested_new_answers":len(rows),"training_started":False,
             "note":("Fill only the recorded answer column. The worksheet contains only new requested "
                     "measurements, not old answers, group identifiers, ignored fields or review roles. "
                     "Keep the original mixed table and reviewed plan. No model fitted.")}
    with new_run(output) as tmp:
        (tmp/"measurements.csv").write_bytes(sheet)
        (tmp/"sheet-manifest.json").write_text(json.dumps(receipt,ensure_ascii=False,indent=2)+"\n")
    return receipt


def import_supplement_sheet(original,plan_path,sheet_path,output,*,confirmed_plan_sha256,additional_sheets=()):
    """Merge verified new answers without modifying old measurements."""
    from .core import new_run,validate_new_run_path
    validate_new_run_path(output)
    if not isinstance(additional_sheets,(list,tuple)) or len(additional_sheets)>=MAX_IMPORT_SHEETS:
        raise ValueError("choose at most eight worksheets for the same supplemental plan")
    raw,plan,sha=_checked_supplement_plan(original,plan_path)
    if confirmed_plan_sha256!=sha:
        raise ValueError("supplemental plan changed; review it before importing a worksheet")
    columns,rows=_measurement_sheet_parts(raw,plan)
    answers,sources,overlap=_collect_sheet_answers((sheet_path,*additional_sheets),columns,rows)
    changed=_restore_sheet_answers(raw,plan,answers)
    checked=_check_supplement_snapshot(raw,plan,sha,changed)
    merged=_worksheet_bytes(columns,([*row[:-1],answers.get(int(row[0]),"")] for row in rows))
    if len(merged)>MAX_CSV_BYTES:
        raise ValueError("merged supplemental worksheet exceeds the local CSV size limit")
    receipt={"state":"numeric_supplement_sheets_imported","sheet_version":1,
             "blank_sheet_sha256":hashlib.sha256(_worksheet_bytes(columns,rows)).hexdigest(),
             "supplied_sheet_count":1+len(additional_sheets),
             "unique_source_sheets":[{"sheet_sha256":h,"recorded_answers":sources[h]} for h in sorted(sources)],
             "identical_overlap_records":len(overlap),"merged_sheet_file":"merged-measurements.csv",
             "merged_sheet_sha256":hashlib.sha256(merged).hexdigest(),"answered_file":"answered.csv",
             "checked_answers":checked,"training_started":False,
             "note":("Compatible new answers were combined. Blanks never erase old answers; conflicts "
                     "require review, and identical input bytes add no evidence. Original files stay "
                     "unchanged; CSV quoting may be normalized. No model fitted.")}
    with new_run(output) as tmp:
        (tmp/"merged-measurements.csv").write_bytes(merged)
        (tmp/"answered.csv").write_bytes(changed)
        (tmp/"import-manifest.json").write_text(json.dumps(receipt,ensure_ascii=False,indent=2)+"\n")
    return receipt

def run_supplement_model(original,answered,plan_path,output,*,confirmed_plan_sha256,confirmed_answered_sha256):
    """Fit old plus requested new fitting answers only; keep the planned split."""
    from .core import validate_new_run_path
    from .numeric_run import _export_numeric
    validate_new_run_path(output)
    raw,plan,sha=_checked_supplement_plan(original,plan_path)
    snapshot=_local_snapshot(answered,MAX_CSV_BYTES,"answered CSV exceeds the local file size limit")
    checked=_check_supplement_snapshot(raw,plan,sha,snapshot)
    if confirmed_plan_sha256!=sha or confirmed_answered_sha256!=checked["answered_csv_sha256"]:
        raise ValueError("confirmed supplemental plan or answered copy changed; review the latest check before training")
    if checked["total_missing_new_answers"]:
        raise ValueError("some requested new answers are still missing; keep the draft until all three roles are complete")
    requested={r["data_record"]:role for role in ROLES
               for r in plan["partitions"][role]["record_locations"]}
    # Use only the verified snapshots. Old answers enter fitting, not
    # validation/review; all other unrequested rows remain unused.
    with io.TextIOWrapper(io.BytesIO(raw),newline="",encoding="utf-8-sig") as stream:
        _,header=next(_csv_records(stream))
    columns=[header.index(c) for c in plan["feature_columns"]]
    values={k:[] for k in ROLES};positions={k:[] for k in ROLES}
    prior=[]
    for n,line,old,row,target in _answer_copy_rows(raw,snapshot,plan["target_column"]):
        role=requested.get(n)
        if old[target].strip():
            if role is not None:
                raise ValueError("supplemental plan overlaps a previously recorded answer")
            prior.append(n-1)
            role="fit"
        if role is not None:
            positions[role].append(n-1)
            values[role].append(([_number(row[j],line,j,"measurement") for j in columns],
                                 _number(row[target],line,target,"numerical answer")))
    if (_digest(prior)!=plan["existing_fit_records_sha256"]
            or len(values["fit"])!=plan["total_proposed_fit_answers"]
            or any(len(values[k])!=plan["partitions"][k]["requested_new_answers"]
                   for k in ("validation","review"))):
        raise ValueError("supplemental fitting positions do not match the reviewed plan")
    selected,scores,name,review_score,baseline_score=_fit_measured_roles(
        values["fit"],values["validation"],values["review"],plan["seed"])
    report={"state":"numeric_supplement_model_exported","plan":plan,"checked_answers":checked,
            "training_labels":len(values["fit"]),"previous_training_labels":len(prior),
            "new_training_labels":len(values["fit"])-len(prior),
            "validation_labels":len(values["validation"]),"review_labels":len(values["review"]),
            "selected_model":name,"validation":scores,"review":review_score,
            "median_reference_review":baseline_score,
            "review_beats_median_mae":review_score["mae"]<baseline_score["mae"],
            "note":("Previously recorded answers were explicitly used for fitting only. New fitting, "
                    "selection and review answers follow the reviewed positions; no resplitting, extra "
                    "measurement, retry or upload. Only the selected predictor and fixed median reference "
                    "see the reserved review. Completeness and disjoint groups do not prove independence "
                    "or future quality. split.npz uses original zero-based positions; prior_fit identifies "
                    "old fitting answers. Use predict-numeric for trusted local inference. For separate-source "
                    "review or comparison, retain the full original mixed table as the pool.")}
    import numpy as np
    _export_numeric(output,selected,plan,report,
                    acquired=np.asarray(positions["fit"],dtype=np.int64),
                    validation=np.asarray(positions["validation"],dtype=np.int64),
                    review=np.asarray(positions["review"],dtype=np.int64),
                    prior_fit=np.asarray(prior,dtype=np.int64))
    return report
