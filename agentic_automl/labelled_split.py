"""Partition original labelled row indices, after explicit duplicate handling."""
from collections import Counter, defaultdict
import random


def partition_labelled(records,review_source,validation_per_category,review_per_category,seed,*,unit):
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
        raise ValueError(f"{unit} draft requires 2–32 answer categories")
    if set(by_category)!=labels:
        raise ValueError("every answer category needs preparation records")
    if review_source is not None:
        counts=Counter(records[i][2] for i in review)
        if set(counts)!=labels or min(counts.values())<2:
            raise ValueError(f"reserved source needs at least two distinct {unit}s in every answer category")
    rng=random.Random(seed)
    training,validation=[],[]
    for label in sorted(by_category):
        indices=by_category[label].copy()
        nreview=review_per_category or 0
        if len(indices)<8+validation_per_category+nreview:
            raise ValueError(f"need at least eight distinct training {unit}s per category after the requested review and validation")
        rng.shuffle(indices)
        validation.extend(indices[:validation_per_category])
        if review_source is None:
            review.extend(indices[validation_per_category:validation_per_category+nreview])
        training.extend(indices[validation_per_category+nreview:])
    return {"training_pool":sorted(training),"validation":sorted(validation),"review":sorted(review)}
