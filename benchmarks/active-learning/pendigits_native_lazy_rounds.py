"""Matched-label full training/acquisition trajectories on development writers."""
import argparse
from itertools import permutations
import json
from pathlib import Path
from time import perf_counter_ns

import numpy as np
from sklearn.metrics import balanced_accuracy_score
from threadpoolctl import threadpool_limits

from gradient_logdet_dev import SEEDS, fit, fingerprint, gradient_parts, gradient_select
from gradient_lazy_sampling import lazy_select
from gradient_lazy_native import NativeSampler
from pendigits_gradient_dev import INITIAL, BUDGET, BATCHES
from pendigits_first_batch_centers import ARCHIVE_SHA256, folds, read_training

ARMS = ("eager", "lazy", "native")
PHASES = ("fit", "prepare", "sample", "review", "total")


def trajectory(x, y, start, eligible, review, seed, batch, arm, native):
    if arm not in ARMS or set(start)&set(eligible) or (set(start)|set(eligible))&set(review):
        raise ValueError("invalid trajectory or overlapping roles")
    chosen, options = start.copy(), eligible.copy()
    rng = np.random.default_rng(seed+2**32)
    fits = fallback = 0
    work = dict(distance_entries=0, proposals=0, rejections=0, refreshes=0)
    batches = []
    duration = dict.fromkeys(PHASES,0)
    begin = perf_counter_ns()
    while True:
        t=perf_counter_ns()
        model=fit(x[chosen],y[chosen],seed)
        duration["fit"] += perf_counter_ns()-t
        fits += model is not None
        if len(chosen)==BUDGET:
            break
        n=min(batch,BUDGET-len(chosen))
        t=perf_counter_ns()
        if model is None:
            fallback += n
            rank=None
        else:
            remaining=x[options]
            p=model.predict_proba(remaining)
            rank=np.argsort(np.sum(p*np.log(np.maximum(p,1e-300)),axis=1),kind="stable")
            z,r=gradient_parts(model.named_steps["standardscaler"].transform(remaining)[rank],p[rank])
        duration["prepare"] += perf_counter_ns()-t
        t=perf_counter_ns()
        if rank is None:
            take=rng.choice(len(options),n,replace=False)
            stats={}
        elif arm=="eager":
            take=rank[gradient_select(z,r,n,"badge",rng)]
            stats={"distance_entries":(n-1)*len(options)}
        elif arm=="lazy":
            ids, counts=lazy_select(z,r,n,rng)
            take=rank[ids]
            stats=vars(counts)
        else:
            ids,stats=native.select(z,r,n,rng)
            take=rank[ids]
        duration["sample"] += perf_counter_ns()-t
        for key in work:work[key]+=stats.get(key,0)
        acquired=options[take]
        batches.append(fingerprint(acquired))
        chosen=np.r_[chosen,acquired]
        options=np.delete(options,take)
    if len(set(chosen))!=BUDGET or set(chosen)&set(review):
        raise AssertionError("budget or review boundary violated")
    t=perf_counter_ns()
    prediction=np.repeat(y[chosen[0]],len(review)) if model is None else model.predict(x[review])
    score=float(balanced_accuracy_score(y[review],prediction))
    duration["review"]=perf_counter_ns()-t
    duration["total"]=perf_counter_ns()-begin
    return dict(initial_sha256=fingerprint(start),review_sha256=fingerprint(review),
                acquired_sha256=fingerprint(chosen),batch_sha256=batches,
                prediction_sha256=fingerprint(prediction),
                rng_tail_sha256=fingerprint(rng.integers(0,2**31,size=16)),
                training_labels=len(chosen),initial_classes=int(len(np.unique(y[start]))),
                final_classes=int(len(np.unique(y[chosen]))),fits=fits,fallback_labels=fallback,
                validation_labels_used=0,review_count=len(review),balanced_accuracy=score,
                work=work),duration


def run(archive,library,timing=False):
    native=NativeSampler(library)
    data,writers=read_training(archive)
    tab=np.asarray(data)
    writers=np.asarray(writers)
    records=[]
    with threadpool_limits(limits=1):
        for fold,idx in enumerate(folds(writers)):
            review=np.asarray(idx)
            pool=np.setdiff1d(np.arange(len(tab)),review)
            assert not set(writers[pool])&set(writers[review])
            for seed in SEEDS:
                order=np.random.default_rng(seed).permutation(pool)
                start,eligible=order[:INITIAL],order[INITIAL:]
                for batch in BATCHES:
                    orders=permutations(ARMS) if timing else (ARMS,)
                    first=None
                    times=[]
                    for arms in orders:
                        pair={arm:trajectory(tab[:,:-1],tab[:,-1],start,eligible,
                                              review,seed,batch,arm,native) for arm in arms}
                        result={arm:pair[arm][0] for arm in ARMS}
                        if first is not None:assert first==result
                        first=result
                        times.append({arm:pair[arm][1] for arm in ARMS})
                    record=dict(fold=fold,seed=seed,batch=batch,**first)
                    if timing:record["timing_ns"]=times
                    records.append(record)
    return dict(scope="reused_development_writer_folds_official_training_only",
                archive_sha256=ARCHIVE_SHA256,initial=INITIAL,budget=BUDGET,
                seeds=SEEDS,records=records)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive",type=Path)
    parser.add_argument("library",type=Path)
    parser.add_argument("--timing",action="store_true")
    args=parser.parse_args()
    print(json.dumps(run(args.archive,args.library,args.timing),sort_keys=True,separators=(",",":")))
