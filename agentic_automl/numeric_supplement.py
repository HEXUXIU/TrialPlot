"""Read-only supplemental numerical measurement design for explicitly mixed tables."""
import json
import random
from collections import Counter

from .numeric_trial import _numeric_roles, _read_numeric_table, _digest, _numeric_schema
from .numeric_measurement_plan import MAX_TOTAL_ANSWERS, ROLES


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


def plan_numeric_supplement(path,target,features,group,seed,fit_new,validation_new,review_new,*,use_existing_for_fit):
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
                                            allow_missing_target=True,record_lines=lines)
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
                    "does not prove it has never been inspected. This proposal has no compatible "
                    "supplemental worksheet or training runner yet. No answers, model or files changed. "
                    "Do not use the ordinary all-blank or complete-table runner for this design.")}
    if len(json.dumps(report,indent=2,ensure_ascii=False).encode("utf-8"))+1>65536:
        raise ValueError("supplemental plan exceeds 64 KiB; choose shorter column names")
    return report
