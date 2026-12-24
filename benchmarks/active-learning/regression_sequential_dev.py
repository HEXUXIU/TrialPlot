"""Development-only sequential numerical acquisition under matched answer counts."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from regression_selection_dev import airfoil, concrete, choices, SEEDS
from yacht_blend_dev import read_source as yacht, SEEDS as YACHT_SEEDS

BUDGETS=(12,24,48)
POLICIES=("uniform","maximin","disagreement","rank_distance")
RECIPES=("ridge","extra_trees")


def models(x,y,seed):
    ridge=make_pipeline(StandardScaler(),Ridge(alpha=1.0)).fit(x,y)
    tree=ExtraTreesRegressor(n_estimators=32,random_state=seed,n_jobs=1).fit(x,y)
    return ridge,tree


def next_batch(scaled,acquired,disagreement,order,count,policy):
    """Only predictor geometry, already acquired positions and model outputs.

    No answer argument. Within-batch coverage is updated without revealing
    any target. A common deterministic priority order breaks all ties.
    """
    acquired=np.asarray(acquired,dtype=int)
    n=len(scaled)
    order=np.asarray(order,dtype=int)
    if (scaled.ndim!=2 or not np.isfinite(scaled).all()
            or not len(acquired) or len(np.unique(acquired))!=len(acquired)
            or np.any(acquired<0) or np.any(acquired>=n)
            or order.shape!=(n,) or not np.array_equal(np.sort(order),np.arange(n))
            or type(count) is not int or not 1<=count<=n-len(acquired)
            or policy not in POLICIES):
        raise ValueError("invalid acquisition inputs")
    disagreement=np.asarray(disagreement,dtype=float)
    if disagreement.shape!=(n,) or not np.isfinite(disagreement).all() or (disagreement<0).any():
        raise ValueError("invalid model disagreement")
    remaining=order[~np.isin(order,acquired)]
    if policy=="uniform":
        return remaining[:count]
    if policy=="disagreement":
        return remaining[np.argsort(-disagreement[remaining],kind="stable")[:count]]
    # Rank multiplier bounded [1,2], finite and invariant under monotone
    # transformations of model disagreement; equal values receive equal rank.
    if policy=="rank_distance":
        scores=disagreement[remaining]
        multiplier=1+np.searchsorted(np.sort(scores),scores,side="right")/len(scores)
    else:
        multiplier=np.ones(len(remaining))
    points=scaled[remaining]
    distance=np.full(len(points),np.inf)
    for i in acquired:
        distance=np.minimum(distance,np.sum((points-scaled[i])**2,axis=1))
    selected=[]
    for _ in range(count):
        i=int(np.argmax(distance*multiplier))
        selected.append(int(remaining[i]))
        distance=np.minimum(distance,np.sum((points-points[i])**2,axis=1))
        distance[i]=-np.inf
    return np.array(selected,dtype=int)


def trajectory(x,pool_y,initial,seed,policy):
    """Reveal only acquired answers at the start of each round."""
    scaled=StandardScaler().fit_transform(x)
    order=np.random.default_rng(seed).permutation(len(x))
    acquired=np.asarray(initial,dtype=int).copy()
    records=[]
    for budget in BUDGETS:
        assert len(acquired)==budget and len(np.unique(acquired))==budget
        # Every arm fits the same model menu at every round, including controls.
        fitted=models(x[acquired],pool_y[acquired],seed)
        records.append((acquired.copy(),fitted))
        if budget==BUDGETS[-1]:
            break
        disagreement=np.abs(fitted[0].predict(x)-fitted[1].predict(x))
        target=BUDGETS[BUDGETS.index(budget)+1]
        picked=next_batch(scaled,acquired,disagreement,order,target-budget,policy)
        acquired=np.concatenate((acquired,picked))
    return records


def score(y,p):
    e=np.abs(y-p)
    return [float(e.mean()),float(e.max())]


def run_one(name,path):
    x,y,g={"acoustic":airfoil,"concrete":concrete,"yacht":yacht}[name](path)
    seeds=YACHT_SEEDS if name=="yacht" else SEEDS
    ledger=[];digest=hashlib.sha256()
    with threadpool_limits(limits=1):
        for fold,(pool,review) in enumerate(GroupKFold(5).split(x,groups=g)):
            assert not np.intersect1d(g[pool],g[review]).size
            for seed in seeds:
                # Same common initial 12 representative records for every arm.
                initial=choices(x[pool],g[pool],BUDGETS[0],seed)[1]
                arms={p:trajectory(x[pool],y[pool],initial,seed,p) for p in POLICIES}
                # Outer features and answers enter only after all selections.
                for policy,traj in arms.items():
                    for budget,(q,fit) in zip(BUDGETS,traj):
                        idx=pool[q]
                        assert len(idx)==budget and not np.intersect1d(idx,review).size
                        digest.update(np.asarray(idx,dtype="<i8").tobytes())
                        preds=[m.predict(x[review]) for m in fit]
                        ledger.append([fold,seed,policy,budget,len(np.unique(g[idx])),
                                       [score(y[review],p) for p in preds]])
    return dict(source_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                query_sha256=digest.hexdigest(),rows=ledger)


def run(a,c,y):
    return dict(scope="three_previously_inspected_development_sources_not_final",
                budgets=BUDGETS,policies=POLICIES,recipes=RECIPES,
                columns=("fold","seed","policy","budget","acquired_groups","outer_scores"),
                score_columns=("MAE","max_absolute_error"),
                datasets={k:run_one(k,p) for k,p in (("acoustic",a),("concrete",c),("yacht",y))})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("acoustic","concrete","yacht"):
        p.add_argument(k,type=Path)
    a=p.parse_args()
    print(json.dumps(run(a.acoustic,a.concrete,a.yacht),sort_keys=True,separators=(",",":"),allow_nan=False))
