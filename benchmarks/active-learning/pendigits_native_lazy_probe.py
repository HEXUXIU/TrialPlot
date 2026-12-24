"""Compare local compiled and numerical eager/lazy samplers, no review scoring."""
import argparse
from itertools import permutations
import json
from pathlib import Path
from time import perf_counter_ns

import numpy as np
from threadpoolctl import threadpool_limits

from gradient_logdet_dev import SEEDS, fit, fingerprint, gradient_parts, gradient_select
from gradient_lazy_sampling import lazy_select
from gradient_lazy_native import NativeSampler
from pendigits_first_batch_centers import ARCHIVE_SHA256, folds, read_training

ARMS=("eager","lazy","native")


def run(archive, library, timing=False):
    native=NativeSampler(library)
    rows,writers=read_training(archive)
    table=np.asarray(rows)
    records=[]
    with threadpool_limits(limits=1):
        for fold,review in enumerate(folds(writers)):
            pool=np.setdiff1d(np.arange(len(table)),review)
            for seed in SEEDS:
                order=np.random.default_rng(seed).permutation(pool)
                initial,remaining=order[:40],order[40:]
                model=fit(table[initial,:-1],table[initial,-1],seed)
                if model is None:raise ValueError("unexpected one-class start")
                x=table[remaining,:-1]
                p=model.predict_proba(x)
                rank=np.argsort(np.sum(p*np.log(np.maximum(p,1e-300)),axis=1),kind="stable")
                z,r=gradient_parts(model.named_steps["standardscaler"].transform(x)[rank],p[rank])
                for n in (20,80):
                    def call(arm):
                        rng=np.random.default_rng(seed+2**32)
                        start=perf_counter_ns()
                        if arm=="eager":
                            ids=gradient_select(z,r,n,"badge",rng)
                            work={"distance_entries":(n-1)*len(z)}
                        elif arm=="lazy":
                            ids,stats=lazy_select(z,r,n,rng)
                            work=vars(stats)
                        else:
                            ids,work=native.select(z,r,n,rng)
                        elapsed=perf_counter_ns()-start
                        assert len(set(ids))==n and min(ids)>=0 and max(ids)<len(z)
                        return fingerprint(remaining[rank[ids]]),work,elapsed
                    orders=permutations(ARMS) if timing else (ARMS,)
                    first=None
                    times=[]
                    for arms in orders:
                        pair={arm:call(arm) for arm in arms}
                        record={arm:{"indices":pair[arm][0],"work":pair[arm][1]} for arm in ARMS}
                        if first is not None:assert record==first
                        first=record
                        times.append([pair[arm][2] for arm in ARMS])
                    record=dict(fold=fold,seed=seed,batch=n,candidates=len(z),**first)
                    if timing:record["triplet_ns"]=times
                    records.append(record)
    return dict(scope="first_acquisition_only_reused_training_cohort_no_review_scoring",
                archive_sha256=ARCHIVE_SHA256,records=records)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive",type=Path)
    parser.add_argument("library",type=Path)
    parser.add_argument("--timing",action="store_true")
    args=parser.parse_args()
    print(json.dumps(run(args.archive,args.library,args.timing),sort_keys=True,separators=(",",":")))
