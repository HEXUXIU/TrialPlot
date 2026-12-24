"""Separate future numerical observations into explicit finite answer budgets."""
import hashlib
import io
import json
import random
from itertools import zip_longest

from .numeric_trial import _numeric_roles, _read_numeric_table, _split_numeric_groups, _digest, _numeric_schema, _number
from .csv_header import MAX_CSV_BYTES, _csv_records
from .bounded_io import read_bounded
from .numeric_run import _decode_json, _same_json

MAX_TOTAL_ANSWERS = 200
ROLES = ("fit", "validation", "review")
MINIMUMS = (8, 4, 4)


def plan_numeric_measurements(path,target,features,group,seed,fit_answers,validation_answers,review_answers,*,acquisition,snapshot=None):
    """Read only a wholly unanswered local candidate table; no fitting or writes."""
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
    if len(json.dumps(result,indent=2,ensure_ascii=False).encode("utf-8"))+1>65536:
        raise ValueError("measurement plan exceeds 64 KiB; choose shorter column names")
    return result


def _local_snapshot(path,limit,message):
    if not path.is_file():
        raise ValueError("use a local regular file")
    with path.open("rb") as f:
        return read_bounded(f,limit,message)


def checked_measurement_answers(candidate,answered,plan_path):
    """Recompute plan and compare exact snapshots; don't expose any answer values.

    The private in-memory return is for a future explicit partial-answer runner.
    Public callers receive the report only. No model is fitted.
    """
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
    replay=plan_numeric_measurements(candidate,plan["target_column"],plan["feature_columns"],
                                     plan["group_column"],plan.get("seed"),*budgets,
                                     acquisition=plan.get("acquisition"),snapshot=raw)
    if not _same_json(replay,plan):
        raise ValueError("measurement plan does not match the original local suggestions; review it again")
    requested={r["data_record"]:name for name in ROLES
               for r in replay["partitions"][name]["record_locations"]}
    changed=_local_snapshot(answered,MAX_CSV_BYTES,"answered CSV exceeds the local file size limit")
    status={k:{"requested_answers":budgets[i],"recorded_answers":0,"missing_record_numbers":[]}
            for i,k in enumerate(ROLES)}
    with (io.TextIOWrapper(io.BytesIO(raw),newline="",encoding="utf-8-sig") as left,
          io.TextIOWrapper(io.BytesIO(changed),newline="",encoding="utf-8-sig") as right):
        before,after=_csv_records(left),_csv_records(right)
        _,h1=next(before,(1,None));_,h2=next(after,(1,None))
        if h1!=h2:
            raise ValueError("answered copy has different column names or order")
        target=h1.index(replay["target_column"])
        for n,pair in enumerate(zip_longest(before,after),1):
            a,b=pair
            if a is None or b is None:
                raise ValueError("answered copy has a different number of data records")
            _,row=a;line,copy=b
            if len(row)!=len(copy):
                raise ValueError(f"answered record {n}: wrong field count")
            if row[:target]!=copy[:target] or row[target+1:]!=copy[target+1:]:
                raise ValueError(f"answered record {n}: a non-answer field changed; return to the original copy")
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
            "candidate_csv_sha256":candidate_sha,"plan_sha256":hashlib.sha256(plan_bytes).hexdigest(),
            "answered_csv_sha256":hashlib.sha256(changed).hexdigest(),
            "reserved_split_sha256":replay["reserved_split_sha256"],
            "total_requested_answers":total,"total_recorded_answers":recorded,
            "total_missing_answers":total-recorded,"partitions":status,"training_started":False,
            "note":("No answer values, group identifiers or input values are listed. Only the exact reviewed "
                    "locations may be filled; keep the remaining cells blank. Completeness is not correctness, "
                    "independence, or permission to train. No model was fitted or file changed. "
                    "A separate explicit partial-answer training step is not yet implemented.")}
    return result,replay,changed


def check_measurement_answers(candidate,answered,plan_path):
    return checked_measurement_answers(candidate,answered,plan_path)[0]
