"""Bounded speculative heap refresh without changing ordered greedy choices."""
import argparse
import hashlib
import heapq
import json
from pathlib import Path
from time import perf_counter_ns

import numpy as np
from sklearn.datasets import load_digits, load_wine, load_breast_cancer
from sklearn.metrics import pairwise_distances
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from facility_lazy import BLOCK, lazy_batch
from native_first_batch_centers import centers
from native_first_batch_fit import SEEDS
from pendigits_first_batch_centers import read_training, folds, ARCHIVE_SHA256

WIDTHS = (1, 8, 32)


def _gain_in_place(dist, nearest, rows):
    # Advanced indexing copies, so neither the table nor nearest changes.
    scratch = dist[rows]
    np.subtract(nearest, scratch, out=scratch)
    np.maximum(scratch, 0, out=scratch)
    return scratch.sum(axis=1)


def grouped_batch(dist, remain, size, width=1):
    """Same score arithmetic and tie order; only speculative refresh changes."""
    if not 1 <= width <= BLOCK:
        raise ValueError("refresh width out of bounds")
    remain = np.sort(np.asarray(remain, dtype=int))
    known = np.setdiff1d(np.arange(len(dist)), remain, assume_unique=True)
    if not len(known) or size < 1 or size > len(remain):
        raise ValueError("need some known records and a feasible new batch")
    nearest = dist[known].min(axis=0)
    heap = []
    for lo in range(0, len(remain), BLOCK):
        rows = remain[lo:lo + BLOCK]
        heap.extend((-float(gain), int(row), 0)
                    for row, gain in zip(rows, _gain_in_place(dist, nearest, rows)))
    heapq.heapify(heap)
    evaluated = len(remain)
    picked = []
    while len(picked) < size:
        neg, row, epoch = heapq.heappop(heap)
        if epoch == len(picked):
            picked.append(row)
            nearest = np.minimum(nearest, dist[row])
        else:
            rows = [row]
            # Never choose while stale higher-priority bounds are pending.
            # Stop before popping a current entry. Reinsert all refreshed
            # entries before inspecting the heap again.
            while len(rows) < width and heap and heap[0][2] != len(picked):
                rows.append(heapq.heappop(heap)[1])
            scores = _gain_in_place(dist, nearest, rows)
            for j, score in zip(rows, scores):
                heapq.heappush(heap, (-float(score), j, len(picked)))
            evaluated += len(rows)
    return np.asarray(picked, dtype=int), evaluated


def benchmark(archive):
    cases = []
    for name, loader in (("digits", load_digits), ("wine", load_wine),
                         ("breast_cancer", load_breast_cancer)):
        x, y = loader(return_X_y=True)
        pool, _ = train_test_split(np.arange(len(y)), test_size=.25, stratify=y, random_state=43)
        cases.append((name, x[pool]))
    rows, writers = read_training(archive)
    rows = np.asarray(rows)
    for fold, held in enumerate(folds(writers)):
        mask = np.ones(len(rows), dtype=bool)
        mask[list(held)] = False
        cases.append((f"pendigits_fold{fold}", rows[mask, :-1]))
    result = {}
    with threadpool_limits(limits=1):
        for name, raw in cases:
            x = StandardScaler().fit_transform(raw)
            dist = pairwise_distances(x)
            records, digest = [], hashlib.sha256()
            for seed in SEEDS[:8]:
                initial = centers(x, 10, seed)
                remain = np.setdiff1d(np.arange(len(x)), initial)
                for size in (10,20):
                    arms = []
                    values = {}
                    # Alternate cyclic execution order over starts and stages.
                    order = np.roll(np.arange(4), (seed + size//10) % 4)
                    for arm in order:
                        t = perf_counter_ns()
                        picked, scans = (lazy_batch(dist,remain,size) if arm==0 else
                                         grouped_batch(dist,remain,size,WIDTHS[arm-1]))
                        values[arm] = (picked, int(scans), perf_counter_ns()-t)
                    base = values[0][0]
                    for arm in range(4):
                        picked, scans, elapsed = values[arm]
                        np.testing.assert_array_equal(base,picked)
                        arms.append([scans,elapsed])
                    assert values[0][1] == values[1][1]
                    digest.update(base.astype("<i8").tobytes())
                    records.append([seed,size,*arms])
                    remain = np.setdiff1d(remain,base)
            result[name]={"distance_bytes":int(dist.nbytes),"choice_sha256":digest.hexdigest(),
                          "records":records}
            del dist
    return {"scope":"exact_ordered_selection_precomputed_distance_only",
            "archive_sha256":ARCHIVE_SHA256,
            "columns":["seed","batch","original","inplace_1","inplace_8","inplace_32"],
            "arm_values":["candidate_rows","elapsed_ns"],"results":result}


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive",type=Path)
    args=p.parse_args()
    print(json.dumps(benchmark(args.archive),separators=(",",":")))
