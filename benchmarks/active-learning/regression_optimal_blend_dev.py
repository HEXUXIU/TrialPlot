"""Weighted-median convex MAE blend on acquired-only grouped OOF predictions."""
import argparse
from fractions import Fraction
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits

from regression_selection_dev import airfoil, concrete, choices, predict, MENU, SEEDS, BUDGETS, POLICIES
from yacht_blend_dev import read_source as yacht, SEEDS as YACHT_SEEDS
from regression_blend_dev import score

PRIOR_SHA="c9daa3435ff978b6df8c7d4beb5056cf251b6a4029bc9fcdbd2faa0aea44c73d"
YACHT_SHA="cf3a8cea905652d5f6a48c459aa0e124badc6b423562aaf415509fabd38b6e3e"


def optimal_weight(y,a,b):
    """Exact optimum for represented input numbers, blend = w*a+(1-w)*b.

    Every nonconstant absolute residual equals |a-b|*|w-knot|;
    restricting knots to [0,1] changes the objective by a constant
    on that domain. A weighted median minimizes the sum. Return
    an exact rational; first cumulative half crossing breaks ties.
    """
    ys,aa,bb=(np.asarray(v,dtype=float) for v in (y,a,b))
    if ys.ndim!=1 or aa.shape!=ys.shape or bb.shape!=ys.shape or not ys.size:
        raise ValueError("expected matching nonempty vectors")
    if not all(np.isfinite(v).all() for v in (ys,aa,bb)):
        raise ValueError("nonfinite blend evidence")
    knots=[]
    for v,p,q in zip(ys,aa,bb):
        v,p,q=map(lambda z:Fraction(float(z)),(v,p,q))
        delta=p-q
        if delta:
            knot=min(Fraction(1),max(Fraction(0),(v-q)/delta))
            knots.append((knot,abs(delta)))
    if not knots:
        return Fraction(0)
    total=sum(w for _,w in knots)
    acc=Fraction(0)
    for k,w in sorted(knots):
        acc+=w
        if acc*2>=total:
            return k
    raise AssertionError("weighted median not found")


def oof_matrix(x,y,g,seed):
    if len(np.unique(g))<3:
        raise ValueError("need at least three acquired groups")
    p=np.empty((len(MENU),len(y)))
    seen=np.zeros(len(y),dtype=int)
    for fit,val in GroupKFold(3).split(x,groups=g):
        assert not np.intersect1d(g[fit],g[val]).size
        for i,m in enumerate(MENU):
            p[i,val]=predict(m,x[fit],y[fit],x[val],seed)
        seen[val]+=1
    if not (seen==1).all() or not np.isfinite(p).all():
        raise ValueError("invalid grouped OOF ledger")
    return p


def apply_weight(w,a,b):
    if w==0:
        return b
    if w==1:
        return a
    return float(w)*a+(1-float(w))*b


def run_one(name,path,prior):
    reader={"acoustic":airfoil,"concrete":concrete,"yacht":yacht}[name]
    x,y,g=reader(path)
    seeds=YACHT_SEEDS if name=="yacht" else SEEDS
    rows=[];digest=hashlib.sha256()
    base=iter(prior["rows"])
    with threadpool_limits(limits=1):
        for fold,(pool,review) in enumerate(GroupKFold(5).split(x,groups=g)):
            assert not np.intersect1d(g[pool],g[review]).size
            for seed in seeds:
                for budget in BUDGETS:
                    for policy,chosen in zip(POLICIES,choices(x[pool],g[pool],budget,seed)[:2]):
                        q=pool[chosen]
                        assert len(np.unique(q))==budget and not np.intersect1d(q,review).size
                        digest.update(np.asarray(q,dtype="<i8").tobytes())
                        old=next(base)
                        assert old[:4]==[fold,seed,budget,policy]
                        oof=oof_matrix(x[q],y[q],g[q],seed)
                        cv=np.abs(oof-y[q]).mean(axis=1)
                        prev_cv=old[10] # grouped CV in both preceding ledger schemas
                        assert cv.tolist()==prev_cv, "previous grouped validation changed"
                        w=optimal_weight(y[q],oof[1],oof[2])
                        vscore=score(apply_weight(w,oof[1],oof[2]),y[q])[0]
                        assert vscore<=min(cv[1:])+1e-10
                        # Commit w before the outer predictors are evaluated.
                        p=np.stack([predict(m,x[q],y[q],x[review],seed) for m in MENU])
                        original=[score(v,y[review]) for v in p]
                        if name=="yacht":
                            assert original==old[-2][:3]
                            rowchoice,groupchoice=old[4:6]
                        else:
                            assert [v[0] for v in original]==old[-1]
                            rowchoice,groupchoice=old[7:9]
                        equal=score(.5*(p[1]+p[2]),y[review])
                        chosen=score(apply_weight(w,p[1],p[2]),y[review])
                        rows.append([fold,seed,budget,policy,rowchoice,groupchoice,
                                     [w.numerator,w.denominator],vscore,original,equal,chosen])
    assert next(base,None) is None
    query=digest.hexdigest()
    assert query==prior.get("selections_sha256",prior.get("query_sha256"))
    return dict(query_sha256=query,rows=rows)


def load_pinned(path,sha):
    raw=gzip.decompress(path.read_bytes())
    if hashlib.sha256(raw).hexdigest()!=sha:
        raise ValueError("unexpected prior ledger")
    return json.loads(raw)


def run(a,c,y):
    here=Path(__file__).parent
    old=load_pinned(here/"regression-selection-dev.json.gz",PRIOR_SHA)["datasets"]
    yp=load_pinned(here/"yacht-blend-dev.json.gz",YACHT_SHA)
    return dict(scope="three_previously_inspected_development_sources",
                prior_raw_sha256=(PRIOR_SHA,YACHT_SHA),
                columns=("fold","seed","budget","policy","row_choice","group_choice","ridge_weight_fraction",
                         "group_oof_blend_mae","single_model_scores","equal_blend_scores","optimal_blend_scores"),
                score_columns=("MAE","largest_absolute_error"),
                datasets={"acoustic":run_one("acoustic",a,old["acoustic"]),
                          "concrete":run_one("concrete",c,old["concrete"]),
                          "yacht":run_one("yacht",y,yp)})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("acoustic",type=Path);p.add_argument("concrete",type=Path);p.add_argument("yacht",type=Path)
    args=p.parse_args()
    print(json.dumps(run(args.acoustic,args.concrete,args.yacht),sort_keys=True,separators=(",",":"),allow_nan=False))
