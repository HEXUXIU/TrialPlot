"""Exact ordered greedy selection using monotonically decreasing gain bounds."""
import heapq
import hashlib
import json
from time import perf_counter_ns

import numpy as np
from sklearn.datasets import load_digits, load_wine, load_breast_cancer
from sklearn.metrics import pairwise_distances
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from facility_continuation import marginal_batch
from native_first_batch_centers import centers
from native_first_batch_fit import SEEDS

BLOCK=64


def _gain(dist, nearest, rows):
    # Same contiguous last-axis reduction as the full-scan implementation.
    return np.maximum(nearest - dist[rows],0).sum(axis=1)


def lazy_batch(dist, remain, size):
    """Returns choices plus number of evaluated candidate rows (not FLOPs).

    Assumes the same finite, nonnegative float64 distances and unique row
    indices as marginal_batch. Each stale score is an upper bound.
    """
    remain = np.sort(np.asarray(remain,dtype=int))
    known = np.setdiff1d(np.arange(len(dist)),remain,assume_unique=True)
    if not len(known) or size < 1 or size > len(remain):
        raise ValueError("need some known records and a feasible new batch")
    nearest=dist[known].min(axis=0)
    heap=[]
    for lo in range(0,len(remain),BLOCK):
        rows=remain[lo:lo+BLOCK]
        heap.extend((-float(gain),int(row),0) for row,gain in zip(rows,_gain(dist,nearest,rows)))
    heapq.heapify(heap)
    evaluated=len(remain)
    picked=[]
    while len(picked)<size:
        neg,row,epoch=heapq.heappop(heap)
        if epoch != len(picked):
            score=float(_gain(dist,nearest,[row])[0])
            evaluated+=1
            heapq.heappush(heap,(-score,row,len(picked)))
        else:
            picked.append(row)
            nearest=np.minimum(nearest,dist[row])
    return np.asarray(picked,dtype=int),evaluated


def benchmark():
    data=[]
    for name,loader in (("digits",load_digits),("wine",load_wine),("breast_cancer",load_breast_cancer)):
        x,y=loader(return_X_y=True)
        pool,_=train_test_split(np.arange(len(y)),test_size=.25,stratify=y,random_state=43)
        x=StandardScaler().fit_transform(x[pool])
        data.append((name,x))
    # This creates a deliberately dense tie case, not a real classification task.
    result={}
    with threadpool_limits(limits=1):
        for name,x in data+[("equal_distance",None)]:
            dist=pairwise_distances(x,metric="euclidean") if x is not None else np.ones((1000,1000))-np.eye(1000)
            n=len(dist)
            samples=[]
            digest=hashlib.sha256()
            for seed in SEEDS[:32]:
                initial=centers(x,10,seed) if x is not None else np.arange(10)
                remain=np.setdiff1d(np.arange(n),initial)
                for b in (10,20):
                    def full():
                        t=perf_counter_ns()
                        p=marginal_batch(dist,remain,b)
                        return p,perf_counter_ns()-t
                    def lazy():
                        t=perf_counter_ns()
                        p,rows=lazy_batch(dist,remain,b)
                        return p,rows,perf_counter_ns()-t
                    if (seed+b)%2==0:
                        a,ta=full()
                        p,rows,tb=lazy()
                    else:
                        p,rows,tb=lazy()
                        a,ta=full()
                    np.testing.assert_array_equal(a,p)
                    digest.update(p.astype("<i8").tobytes())
                    scans=b*len(remain)-b*(b-1)//2
                    samples.append([int(seed),b,int(scans),int(rows),ta,tb])
                    remain=np.setdiff1d(remain,p)
            result[name]={"pool_size":n,"distance_bytes":dist.nbytes,
                          "choice_sha256":digest.hexdigest(),"samples":samples}
    return {"scope":"precomputed_distance_selection_only","columns":["seed","batch","full_candidate_rows","lazy_candidate_rows","full_ns","lazy_ns"],"results":result}


if __name__=="__main__":
    with threadpool_limits(limits=1):
        print(json.dumps(benchmark(),separators=(",",":")))
