"""Create an explicit bounded local text trial draft, without fitting."""
from collections import defaultdict,Counter
import random

from .numeric_run import _read_json,_same_json
from .numeric_trial import _digest,MAX_ROWS
from .text_check import prepare_text_audit

AUDIT_FIELDS=("text_column","target_column","source_column","review_source","text_policy")


def _checked_text_audit(path,audit):
    if (not isinstance(audit,dict) or audit.get("state")!="text_data_checked_not_started"
            or any(k not in audit for k in AUDIT_FIELDS)):
        raise ValueError("use the saved check-text-data audit")
    report,records=prepare_text_audit(path,audit["text_column"],audit["target_column"],
        source_column=audit["source_column"],review_source=audit["review_source"],
        text_policy=audit["text_policy"])
    if not _same_json(audit,report):
        raise ValueError("text CSV or audited choices changed; review a fresh audit")
    return report,records


def _partition(records,review_source,validation_per_category,review_per_category,seed):
    # records map retained source indices to unchanged original row tuples.
    by_category=defaultdict(list)
    review=[]
    for i,row in records.items():
        if review_source is not None and row[3]==review_source:
            review.append(i)
        else:
            by_category[row[2]].append(i)
    labels={r[2] for r in records.values()}
    if not 2<=len(labels)<=32:
        raise ValueError("text draft requires 2–32 answer categories")
    if set(by_category)!=labels:
        raise ValueError("every answer category needs preparation records")
    if review_source is not None:
        counts=Counter(records[i][2] for i in review)
        if set(counts)!=labels or min(counts.values())<2:
            raise ValueError("reserved source needs at least two distinct texts in every answer category")
    rng=random.Random(seed)
    training,validation=[],[]
    for label in sorted(by_category):
        indices=by_category[label].copy()
        nreview=review_per_category or 0
        if len(indices)<8+validation_per_category+nreview:
            raise ValueError("need at least eight distinct training texts per category after the requested review and validation")
        rng.shuffle(indices)
        validation.extend(indices[:validation_per_category])
        if review_source is None:
            review.extend(indices[validation_per_category:validation_per_category+nreview])
        training.extend(indices[validation_per_category+nreview:])
    return {"training_pool":sorted(training),"validation":sorted(validation),"review":sorted(review)}


def prepare_text_trial(path,audit,*,validation_per_category,review_per_category=None,
                       seed=17,one_per_normalized_group=False,exclude_cross_source_repeats=False):
    report,rows=_checked_text_audit(path,audit)
    if type(seed) is not int or not 0<=seed<2**32:
        raise ValueError("choose an integer seed from 0 to 4294967295")
    if type(validation_per_category) is not int or not 2<=validation_per_category<=MAX_ROWS:
        raise ValueError("choose at least two validation texts per category")
    source=report["review_source"]
    if source is None:
        if type(review_per_category) is not int or not 2<=review_per_category<=MAX_ROWS:
            raise ValueError("explicitly choose at least two review texts per category or audit a reserved source")
    elif review_per_category is not None:
        raise ValueError("reserved-source review uses all eligible texts; do not set a random review count")
    if type(one_per_normalized_group) is not bool or type(exclude_cross_source_repeats) is not bool:
        raise ValueError("repeat decisions must be explicit boolean choices")
    if report["blank_answers"]:
        raise ValueError("complete the blank answers before creating a labelled text draft")
    groups=defaultdict(list)
    for i,row in enumerate(rows):
        groups[row[1]].append(i)
    kept={}
    excluded_cross,excluded_repeat=[],[]
    for indices in groups.values():
        if len({rows[i][2] for i in indices})>1:
            raise ValueError("normalized texts have conflicting answers; clarify before drafting")
        if len({rows[i][3] for i in indices})>1:
            if not exclude_cross_source_repeats:
                raise ValueError("texts occur in multiple sources; explicitly exclude whole crossing groups or revise the source table")
            excluded_cross.extend(indices)
            continue
        if len(indices)>1:
            if not one_per_normalized_group:
                raise ValueError("repeated normalized texts need clarification; explicitly keep one representative per consistent group or revise the table")
            excluded_repeat.extend(indices[1:])
        kept[indices[0]]=rows[indices[0]]
    if {r[2] for r in kept.values()}!={r[2] for r in rows}:
        raise ValueError("repeat decisions would remove an entire answer category")
    parts=_partition(kept,source,validation_per_category,review_per_category,seed)
    exclusions={"cross_source":sorted(excluded_cross),"repeated":sorted(excluded_repeat)}
    def counts(indices):
        return {"records":len(indices),"answer_categories":len({rows[i][2] for i in indices}),
                "smallest_category_records":min(Counter(rows[i][2] for i in indices).values())}
    draft={"state":"text_draft_not_started","audit":report,
           "validation_per_category":validation_per_category,"review_per_category":review_per_category,
           "seed":seed,"one_per_normalized_group":one_per_normalized_group,
           "exclude_cross_source_repeats":exclude_cross_source_repeats,
           "excluded_cross_source_records":len(excluded_cross),"excluded_repeat_records":len(excluded_repeat),
           "retained_records":len(kept),
           "partitions":{k:counts(v) for k,v in parts.items()},
           "partition_sha256":_digest(parts),"excluded_indices_sha256":_digest(exclusions),
           "training_started":False,
           "note":"No model was fitted. Original records are unchanged. With explicit repeat choices, "
                  "whole normalized groups crossing sources are excluded, and only the earliest original record "
                  "of a consistent within-source normalized group is retained. This can discard meaningful "
                  "verbatim variation; choose it only if appropriate. Exact normalized input keys never cross "
                  "partitions. Without a reserved source the stratified review may share sources with preparation. "
                  "Counts are not independence, representativeness, accuracy or training authorization. "
                  "Recorded answers are used to stratify partitions; this is not a label-acquisition method."}
    return draft,rows,parts,exclusions


def draft_text(path,audit_path,**kwargs):
    return prepare_text_trial(path,_read_json(audit_path),**kwargs)[0]
