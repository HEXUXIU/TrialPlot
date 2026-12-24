"""Development-only risk-ranking probe on previously inspected numerical tables."""
import argparse
import gzip
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from scipy.spatial.distance import cdist
from scipy.stats import spearmanr
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from regression_sequential_dev import (
    airfoil, concrete, yacht, choices, trajectory, SEEDS, YACHT_SEEDS, BUDGETS, RECIPES
)

RISKS=("outside_columns","full_pool_nearest","acquired_nearest","model_disagreement")


def nearest_and_limit(reference, groups, evaluation):
    """Euclidean distance in a shared pool-scaled feature space.

    The descriptive cutoff is the 95th percentile (nearest rank) of
    original records' distances to a record from a different group.
    It is not a probabilistic bound; measured answers are not needed.
    """
    reference=np.asarray(reference,dtype=float)
    evaluation=np.asarray(evaluation,dtype=float)
    groups=np.asarray(groups)
    if (reference.ndim!=2 or evaluation.ndim!=2
            or reference.shape[1]!=evaluation.shape[1] or not len(reference)
            or groups.shape!=(len(reference),) or np.unique(groups).size<2
            or not np.isfinite(reference).all() or not np.isfinite(evaluation).all()):
        raise ValueError("finite matching inputs and at least two reference groups required")
    pair=cdist(reference,reference,"sqeuclidean")
    pair[groups[:,None]==groups[None,:]]=np.inf
    reference_nearest=pair.min(axis=1)
    out=cdist(evaluation,reference,"sqeuclidean").min(axis=1)
    if not np.isfinite(reference_nearest).all() or not np.isfinite(out).all():
        raise ValueError("nonfinite distance")
    cutoff=float(np.sort(reference_nearest)[math.ceil(.95*len(reference))-1])
    # Squared lengths preserve ranking and avoid unnecessary square roots.
    return out,cutoff


def half_risk_error(risk,errors):
    """Expected MAE of retaining the nearest lower half; uniform tie weights.

    This is diagnostic only. Fractional tied weights are an expectation,
    not an actual dropped/retained set or additional answer acquisition.
    """
    risk=np.asarray(risk,dtype=float);errors=np.asarray(errors,dtype=float)
    if (risk.ndim!=1 or risk.shape!=errors.shape or not len(risk)
            or not np.isfinite(risk).all() or not np.isfinite(errors).all()
            or np.any(errors<0)):
        raise ValueError("invalid risk and error vectors")
    n=math.ceil(len(risk)/2)
    cutting=np.partition(risk,n-1)[n-1]
    below=risk<cutting
    tied=risk==cutting
    fraction=(n-int(below.sum()))/int(tied.sum())
    return float((errors[below].sum()+fraction*errors[tied].sum())/n)


def diagnose(risk,errors):
    rho=None
    if np.ptp(risk)>0 and np.ptp(errors)>0:
        rho=float(spearmanr(risk,errors).statistic)
    return [half_risk_error(risk,errors),rho]


def run_one(name,path,expected):
    x,y,g={"acoustic":airfoil,"concrete":concrete,"yacht":yacht}[name](path)
    seeds=YACHT_SEEDS if name=="yacht" else SEEDS
    old={(fold,seed,budget):(groups,scores) for fold,seed,policy,budget,groups,scores in expected["rows"]
         if policy=="uniform"}
    ledger=[];digest=hashlib.sha256()
    with threadpool_limits(limits=1):
        for fold,(pool,review) in enumerate(GroupKFold(5).split(x,groups=g)):
            assert not np.intersect1d(g[pool],g[review]).size
            scaled=StandardScaler().fit(x[pool])
            reference=scaled.transform(x[pool]); evaluation=scaled.transform(x[review])
            # All transformations and the full-pool limit learn only from
            # the original pool. Outer input distance does not choose a model,
            # alter acquisitions, or fit thresholds using outer answers.
            full,full_limit=nearest_and_limit(reference,g[pool],evaluation)
            outside=((x[review]<x[pool].min(axis=0))|(x[review]>x[pool].max(axis=0))).sum(axis=1)
            for seed in seeds:
                initial=choices(x[pool],g[pool],BUDGETS[0],seed)[1]
                for budget,(q,fitted) in zip(BUDGETS,trajectory(x[pool],y[pool],initial,seed,"uniform")):
                    idx=pool[q]
                    assert not np.intersect1d(idx,review).size
                    digest.update(np.asarray(idx,dtype="<i8").tobytes())
                    acquired,acq_limit=nearest_and_limit(reference[q],g[idx],evaluation)
                    predictions=[m.predict(x[review]) for m in fitted]
                    risks=(outside,full,acquired,np.abs(predictions[0]-predictions[1]))
                    # Evaluate only after risks and cutoffs are calculated.
                    abs_errors=[np.abs(p-y[review]) for p in predictions]
                    scores=[[float(e.mean()),float(e.max())] for e in abs_errors]
                    assert old.pop((fold,seed,budget))==(len(np.unique(g[idx])),scores)
                    methods=[[diagnose(risk,e) for risk in risks] for e in abs_errors]
                    def flagged(dist,cut):
                        flag=dist>cut
                        return [int(flag.sum()),[
                            None if not flag.any() else float(e[flag].mean()) for e in abs_errors],
                            [None if flag.all() else float(e[~flag].mean()) for e in abs_errors]]
                    ledger.append([fold,seed,budget,len(review),scores,
                                   int((outside>0).sum()),flagged(full,full_limit),
                                   flagged(acquired,acq_limit),methods])
    assert not old
    return dict(source_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                acquisitions_sha256=digest.hexdigest(),previous_uniform_scores_matched=True,rows=ledger)


def run(a,c,y,prior):
    with gzip.open(prior,"rt") as f:previous=json.load(f)
    return dict(scope="previously_inspected_development_diagnostic_not_confidence_or_sota",
                risks=RISKS,recipes=RECIPES,
                columns=("fold","seed","budget","review_records","baseline_scores","outside_records",
                         "pool_cutoff","acquired_cutoff","risk_by_recipe"),
                cutoff_columns=("flagged_count","flagged_mae_by_recipe","unflagged_mae_by_recipe"),
                risk_columns=("expected_lower_half_mae","spearman_rho_or_null"),
                datasets={k:run_one(k,p,previous["datasets"][k]) for k,p in
                          (("acoustic",a),("concrete",c),("yacht",y))})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("acoustic","concrete","yacht"):p.add_argument(k,type=Path)
    p.add_argument("--prior",type=Path,default=Path(__file__).with_name("regression-sequential-dev.json.gz"))
    a=p.parse_args()
    print(json.dumps(run(a.acoustic,a.concrete,a.yacht,a.prior),sort_keys=True,separators=(",",":"),allow_nan=False))
