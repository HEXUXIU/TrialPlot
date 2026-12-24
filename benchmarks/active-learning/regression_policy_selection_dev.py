"""Development: select next-batch acquisition policy using only first 24 answers."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from regression_sequential_dev import (
    airfoil, concrete, yacht, choices, models, next_batch, score,
    SEEDS, YACHT_SEEDS, POLICIES, RECIPES,
)


def policy_choice(x,y,g,seed):
    """Three whole-group held-back simulations, solely inside acquired labels.

    Inside each fold, use half of available fit records as common initial
    examples and add half of the remaining records using one policy.
    The hidden inner validation groups never participate in querying.
    All policy/recipe choices are retrospective only to acquired labels.
    """
    if len(x)!=24 or len(y)!=24 or len(g)!=24 or np.unique(g).size<3:
        raise ValueError("need 24 acquired points across at least three groups")
    errors=np.empty((len(POLICIES),len(RECIPES),len(x)))
    seen=np.zeros(len(x),dtype=int)
    audit=[]
    for i,(pool,val) in enumerate(GroupKFold(3).split(x,groups=g)):
        assert not np.intersect1d(g[pool],g[val]).size
        if len(pool)<4:
            raise ValueError("too few distinct inner fitting records")
        order=np.random.default_rng(seed+i).permutation(len(pool))
        start=order[:len(pool)//2]
        additional=(len(pool)-len(start))//2
        xp,yp=x[pool],y[pool]
        scaled=StandardScaler().fit_transform(xp)
        a,b=models(xp[start],yp[start],seed)
        d=np.abs(a.predict(xp)-b.predict(xp))
        for j,policy in enumerate(POLICIES):
            new=next_batch(scaled,start,d,order,additional,policy)
            selected=np.concatenate((start,new))
            assert len(np.unique(selected))==len(start)+additional
            # Only already-acquired labels enter these inner simulations.
            for k,m in enumerate(models(xp[selected],yp[selected],seed)):
                errors[j,k,val]=np.abs(m.predict(x[val])-y[val])
        seen[val]+=1
        audit.append([len(pool),len(val),len(start),additional])
    if not (seen==1).all() or not np.isfinite(errors).all():
        raise ValueError("invalid inner policy error ledger")
    means=errors.mean(axis=2)
    return np.argmin(means,axis=0),means,audit


def final_candidates(x,y,acquired,seed):
    """Shared 24 answers; fix all counterfactual next batches before reveal."""
    scaled=StandardScaler().fit_transform(x)
    order=np.random.default_rng(seed).permutation(len(x))
    a,b=models(x[acquired],y[acquired],seed)
    d=np.abs(a.predict(x)-b.predict(x))
    return [np.concatenate((acquired,next_batch(scaled,acquired,d,order,24,p))) for p in POLICIES]


def run_one(name,path):
    x,y,g={"acoustic":airfoil,"concrete":concrete,"yacht":yacht}[name](path)
    seeds=YACHT_SEEDS if name=="yacht" else SEEDS
    ledger=[];digest=hashlib.sha256()
    with threadpool_limits(limits=1):
        for fold,(pool,review) in enumerate(GroupKFold(5).split(x,groups=g)):
            assert not np.intersect1d(g[pool],g[review]).size
            for seed in seeds:
                xp,yp=x[pool],y[pool]
                initial=choices(xp,g[pool],12,seed)[1]
                order=np.random.default_rng(seed).permutation(len(pool))
                # The first continuation is uniformly selected, common for all arms.
                acquired=np.concatenate((initial,order[~np.isin(order,initial)][:12]))
                selected,inner,audit=policy_choice(xp[acquired],yp[acquired],g[pool[acquired]],seed)
                queries=final_candidates(xp,yp,acquired,seed)
                # The selector is committed before any newly proposed labels
                # or outer evaluation features/labels are exposed.
                scores=[]
                for q in queries:
                    assert len(q)==len(np.unique(q))==48
                    digest.update(np.asarray(pool[q],dtype="<i8").tobytes())
                    preds=[m.predict(x[review]) for m in models(xp[q],yp[q],seed)]
                    scores.append([score(y[review],p) for p in preds])
                chosen=[scores[i][k] for k,i in enumerate(selected)]
                ledger.append([fold,seed,selected.tolist(),inner.tolist(),audit,scores,chosen])
    return dict(source_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                query_sha256=digest.hexdigest(),rows=ledger)


def run(a,c,y):
    return dict(scope="three_previously_inspected_development_sources_not_final",
                policies=POLICIES,recipes=RECIPES,
                columns=("fold","seed","selected_policy_indices_by_recipe","inner_mae_by_policy_recipe",
                         "inner_fold_counts_pool_val_start_add","outer_scores_by_policy_recipe","chosen_scores_by_recipe"),
                score_columns=("MAE","max_absolute_error"),
                datasets={k:run_one(k,p) for k,p in (("acoustic",a),("concrete",c),("yacht",y))})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("acoustic","concrete","yacht"):
        p.add_argument(k,type=Path)
    a=p.parse_args()
    print(json.dumps(run(a.acoustic,a.concrete,a.yacht),sort_keys=True,separators=(",",":"),allow_nan=False))
