"""Blind optimal-design acquisition, matched existing numeric development folds."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from sklearn.model_selection import GroupKFold, KFold
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

import concrete_regression_dev as concrete
import energy_regression_dev as energy

POLICIES = ("uniform","centers","balanced","D","V")
BUDGETS = (12,24,48)


def design(raw, budget, seed, method):
    """Regularized posterior design using only available candidate features.

    D: maximize log-determinant increase (equivalent to leverage).
    V: maximize pool-average predictive variance reduction.
    Mixed-D: alternate a remaining seeded-permutation row and D.
    All use the same fixed, standardized, intercept-augmented design space.
    """
    raw = np.asarray(raw,dtype=np.float64)
    if (raw.ndim!=2 or not len(raw) or not raw.shape[1] or
            not np.isfinite(raw).all() or not 1<=budget<=len(raw) or method not in ("D","V","mixed-D")):
        raise ValueError("invalid design pool or budget")
    # Tie break in a seeded common row order, with no target information.
    order = np.random.default_rng(seed).permutation(len(raw))
    z = np.column_stack((np.ones(len(raw)),StandardScaler().fit_transform(raw[order])))
    if not np.isfinite(z).all():
        raise ValueError("invalid standardized design")
    covariance = z.T@z/len(z)
    inverse = np.eye(z.shape[1])
    available = np.ones(len(z),dtype=bool)
    picked = []
    objectives = [float(np.trace(covariance@inverse))]
    for step in range(budget):
        if method=="mixed-D" and step%2==0:
            i=int(np.flatnonzero(available)[0])
            u_i=z[i]@inverse
            lever=float(u_i@z[i])
            if not np.isfinite(lever) or lever<0:
                raise ValueError("numerical design update failed")
            picked.append(i)
            available[i]=False
            inverse-=np.outer(u_i,u_i)/(1+lever)
            objectives.append(float(np.trace(covariance@inverse)))
            continue
        u = z@inverse
        leverage = np.einsum("ij,ij->i",u,z)
        if method in ("D","mixed-D"):
            score = leverage
        else:
            score = np.einsum("ij,ij->i",u@covariance,u)/(1+leverage)
        if not np.isfinite(score).all() or np.any(leverage<0):
            raise ValueError("numerical design update failed")
        score[~available] = -np.inf
        i = int(np.argmax(score))
        picked.append(i)
        available[i] = False
        inverse -= np.outer(u[i],u[i])/(1+leverage[i])
        objectives.append(float(np.trace(covariance@inverse)))
    return order[picked],objectives


def run(energy_path, concrete_path):
    examples = (
        ("energy",energy.read_archive(energy_path),4,"geometry",energy.SEEDS,energy.evaluate,energy.SHA256),
        ("concrete",concrete.read_source(concrete_path),5,"mixture",concrete.SEEDS,concrete.evaluate,concrete.SHA256),
    )
    records=[]
    digest=hashlib.sha256()
    splits=[]
    with threadpool_limits(limits=1):
        for name,(x,y,groups),k,group_name,seeds,evaluate,pin in examples:
            for split,folds in (("row",KFold(k,shuffle=True,random_state=43).split(x)),
                                (group_name,GroupKFold(k).split(x,groups=groups))):
                for fold,(pool,review) in enumerate(folds):
                    assert not np.intersect1d(pool,review).size
                    shared=np.intersect1d(groups[pool],groups[review])
                    if split!= "row":
                        assert not len(shared)
                    splits.append([name,split,fold,len(pool),len(review),len(shared)])
                    standardized=StandardScaler().fit_transform(x[pool])
                    for seed in seeds:
                        seq_d, obj_d = design(x[pool],max(BUDGETS),seed,"D")
                        seq_v, obj_v = design(x[pool],max(BUDGETS),seed,"V")
                        for budget in BUDGETS:
                            selections=(*energy.choices(x[pool],groups[pool],budget,seed),
                                        seq_d[:budget],seq_v[:budget])
                            arms=[]
                            for method,chosen in zip(POLICIES,selections):
                                q=pool[chosen]
                                assert len(set(q))==budget and not np.intersect1d(q,review).size
                                digest.update(np.asarray(q,dtype="<i8").tobytes())
                                selected=standardized[chosen]
                                distance=standardized[:,None,:]-selected[None,:,:]
                                nearest=np.min(np.einsum("ijk,ijk->ij",distance,distance),axis=1)
                                arms.append([len(np.unique(groups[q])),len(np.unique(x[q],axis=0)),
                                             round(float(nearest.mean()),8),
                                             round(float(np.einsum("ij,ij->i",selected,selected).mean()),8),
                                             evaluate(x,y,q,review,seed)])
                            records.append([name,split,fold,seed,budget,arms,
                                            [round(obj_d[budget],10),round(obj_v[budget],10)]])
    return dict(scope="reused_numeric_development_folds_blind_design_not_final_evaluation",
                source_sha256={name:pin for name,_,_,_,_,_,pin in examples},
                policies=POLICIES, metrics=("MAE","RMSE"), models=("median","ridge","extra_trees"),
                columns=("dataset","split","fold","seed","budget","arms","average_design_variance_D_V"),
                arm_columns=("groups","distinct_vectors","mean_pool_nearest_squared",
                             "mean_selected_squared_norm","scores"),
                splits=splits, records=records,query_sha256=digest.hexdigest())


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--energy",type=Path,required=True)
    p.add_argument("--concrete",type=Path,required=True)
    a=p.parse_args()
    print(json.dumps(run(a.energy,a.concrete),sort_keys=True,separators=(",",":"),allow_nan=False))
