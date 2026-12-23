"""Greedy marginal coverage of an already labeled pool; development only."""
import hashlib
import json

import numpy as np
from sklearn.datasets import load_digits, load_wine, load_breast_cancer
from sklearn.metrics import balanced_accuracy_score, pairwise_distances
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from mixed_sequential import next_batch
from native_first_batch_centers import centers
from native_first_batch_fit import fit_one, SEEDS
from sequential_first_batch import trajectory, BUDGETS

POLICIES = ("entropy", "remaining_centers", "marginal_coverage", "one_shot_centers")


def marginal_batch(dist, remain, size):
    """Minimize mean nearest acquired distance by exact greedy marginal gains.

    The given distances depend on pool predictors only. Already acquired
    indices are the complement of remain; ties follow ascending source row.
    """
    remain = np.sort(np.asarray(remain, dtype=int))
    n = len(dist)
    known = np.setdiff1d(np.arange(n), remain, assume_unique=True)
    if not len(known) or size < 1 or size > len(remain):
        raise ValueError("need some known records and a feasible new batch")
    nearest = dist[known].min(axis=0)
    choices = []
    for _ in range(size):
        # Treat all pool records equally; already covered regions have
        # smaller marginal gains. No labels or held-out predictors are used.
        gain = np.maximum(nearest - dist[remain], 0).sum(axis=1)
        best = int(gain.argmax())
        row = remain[best]
        choices.append(row)
        nearest = np.minimum(nearest, dist[row])
        remain = np.delete(remain, best)
    return np.asarray(choices, dtype=int)


def run():
    result = {}
    with threadpool_limits(limits=1):
        for name, loader in (("digits", load_digits), ("wine", load_wine),
                             ("breast_cancer", load_breast_cancer)):
            x,y = loader(return_X_y=True)
            if len(np.unique(x,axis=0)) != len(x):
                raise ValueError("duplicate predictors require grouped evaluation")
            pool,dev = train_test_split(np.arange(len(y)), test_size=.25,
                                        stratify=y, random_state=43)
            raw,labels = x[pool],y[pool]
            scaled = StandardScaler().fit_transform(raw)
            dist = pairwise_distances(scaled,metric="euclidean")
            records, digest = [], hashlib.sha256()
            for seed in SEEDS[:32]:
                order = np.random.default_rng(seed).permutation(len(raw))
                initial = centers(scaled,10,seed)
                def acquire(i):
                    return labels[i]
                arms = [trajectory(raw,acquire,x[dev],initial,order),
                        trajectory(raw,acquire,x[dev],initial,order,
                                   next_batch(raw,scaled,order,seed,"coverage")),
                        trajectory(raw,acquire,x[dev],initial,order,
                                   lambda model,remain,size: marginal_batch(dist,remain,size))]
                one_shot = []
                for budget in BUDGETS:
                    picked = centers(scaled,budget,seed)
                    one_shot.append((picked,len(np.unique(acquire(picked))),
                                     fit_one(raw,labels,picked,x[dev])))
                for i,budget in enumerate(BUDGETS):
                    row = [seed,budget]
                    for h in [*arms,one_shot]:
                        picked,count,pred = h[i]
                        assert len(picked)==len(set(picked))==budget
                        digest.update(picked.astype("<i8").tobytes())
                        row.append([count,float(balanced_accuracy_score(y[dev],pred)),
                                    float(dist[picked].min(axis=0).mean())])
                    records.append(row)
            result[name]={"distance_bytes":dist.nbytes,"pool_records":len(pool),
                          "order_ledger_sha256":digest.hexdigest(),"records":records}
    return {"scope":"development_fixed_split_not_final","columns":["seed","labels",*POLICIES],
            "arm_values":["classes_seen","development_balanced_accuracy","pool_mean_nearest_distance"],
            "results":result}


if __name__=="__main__":
    print(json.dumps(run(),separators=(",",":")))
