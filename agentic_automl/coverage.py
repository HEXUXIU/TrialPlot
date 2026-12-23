"""Bounded label-blind marginal coverage on a numeric candidate pool."""
import heapq

import numpy as np
from sklearn.metrics import pairwise_distances

MAX_COVERAGE_ROWS = 2000
MAX_COVERAGE_BUDGET = 40
_BLOCK = 64


def select_coverage(scaled, available, budget):
    """Choose only unanswered rows, accounting for all previously answered rows.

    The caller standardizes the entire pool. Maximize greedy decrease in
    sum of distances to the nearest selected row, not prediction accuracy.
    Only the locations of existing answers, not their values, are used.
    """
    if len(scaled) > MAX_COVERAGE_ROWS or budget > MAX_COVERAGE_BUDGET:
        raise ValueError("marginal coverage supports at most 2,000 records and 40 new answers; choose a smaller batch or another method")
    remain = np.asarray(available,dtype=int)
    if (remain.ndim != 1 or len(np.unique(remain)) != len(remain)
            or not 1 <= budget <= len(remain) < len(scaled)
            or np.any(remain < 0) or np.any(remain >= len(scaled))):
        raise ValueError("marginal coverage requires existing answers and distinct unanswered records")
    known = np.setdiff1d(np.arange(len(scaled)),remain,assume_unique=True)
    try:
        with np.errstate(over="raise", invalid="raise"):
            dist = pairwise_distances(scaled, metric="euclidean")
    except FloatingPointError:
        raise ValueError("measurements cannot be safely compared; review their units") from None
    if not np.isfinite(dist).all():
        raise ValueError("measurements cannot be safely compared; review their units")
    nearest = dist[known].min(axis=0)

    def gains(rows):
        # Advanced indexing copies the selected distance rows.
        scratch = dist[rows]
        np.subtract(nearest,scratch,out=scratch)
        np.maximum(scratch,0,out=scratch)
        return scratch.sum(axis=1)

    heap = []
    for lo in range(0,len(remain),_BLOCK):
        rows = remain[lo:lo+_BLOCK]
        heap.extend((-float(score),int(row),0) for row,score in zip(rows,gains(rows)))
    heapq.heapify(heap)
    chosen = []
    while len(chosen)<budget:
        neg,row,epoch = heapq.heappop(heap)
        if epoch != len(chosen):
            # Nearest distances can only decrease; stale gains are upper
            # bounds. Ascending original row breaks equal-gain ties.
            heapq.heappush(heap,(-float(gains([row])[0]),row,len(chosen)))
        else:
            chosen.append(row)
            nearest = np.minimum(nearest,dist[row])
    return np.asarray(chosen,dtype=int)
