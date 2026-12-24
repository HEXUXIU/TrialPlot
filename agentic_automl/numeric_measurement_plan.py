"""Separate future numerical observations into explicit finite answer budgets."""
import json
import random

from .numeric_trial import _numeric_roles, _read_numeric_table, _split_numeric_groups, _digest, _numeric_schema

MAX_TOTAL_ANSWERS = 200
ROLES = ("fit", "validation", "review")
MINIMUMS = (8, 4, 4)


def plan_numeric_measurements(path,target,features,group,seed,fit_answers,validation_answers,review_answers,*,acquisition):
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
                                             record_lines=lines,require_blank_target=True)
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
