"""Fixed development blend policies on the preceding matched-acquisition cases."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits

from regression_selection_dev import airfoil, concrete, choices, predict, MENU, SEEDS, BUDGETS, POLICIES

PRIOR_RAW_SHA = "c9daa3435ff978b6df8c7d4beb5056cf251b6a4029bc9fcdbd2faa0aea44c73d"
BLENDS = ("equal_learned", "equal_all", "row_inverse_mae", "group_inverse_mae")


def inverse_mae(scores):
    s=np.asarray(scores,dtype=float)
    if s.shape!=(len(MENU),) or not np.isfinite(s).all() or (s<0).any():
        raise ValueError("invalid acquired-only validation error")
    zero=s==0
    if zero.any():
        return zero/zero.sum()
    # Scale before taking the reciprocal: ratios stay <= 1 without
    # overflow, including tiny positive finite errors.
    weight=s.min()/s
    return weight/weight.sum()


def blend_weights(row_cv,group_cv):
    return np.stack(([0.,.5,.5], [1/3]*3, inverse_mae(row_cv),inverse_mae(group_cv)))


def score(prediction, truth):
    a=np.abs(prediction-truth)
    return [float(a.mean()),float(a.max())]


def run_one(name,path,v):
    x,y,g=(airfoil if name=="acoustic" else concrete)(path)
    if hashlib.sha256(path.read_bytes()).hexdigest()!=v["source_sha256"]:
        raise ValueError("prior source mismatch")
    out=[]
    digest=hashlib.sha256()
    prior=iter(v["rows"])
    with threadpool_limits(limits=1):
        for fold,(pool,review) in enumerate(GroupKFold(5).split(x,groups=g)):
            assert not np.intersect1d(g[pool],g[review]).size
            for seed in SEEDS:
                for budget in BUDGETS:
                    for policy,chosen in zip(POLICIES,choices(x[pool],g[pool],budget,seed)[:2]):
                        q=pool[chosen]
                        digest.update(np.asarray(q,dtype="<i8").tobytes())
                        base=next(prior)
                        assert base[:4]==[fold,seed,budget,policy]
                        assert len(np.unique(q))==budget and not np.intersect1d(q,review).size
                        # Freeze all coefficients from the earlier acquired-only
                        # OOF score ledger before fitting for outer review.
                        weights=blend_weights(base[9],base[10])
                        p=np.stack([predict(m,x[q],y[q],x[review],seed) for m in MENU])
                        original=[score(row,y[review]) for row in p]
                        assert [s[0] for s in original]==base[-1], "previous controls changed"
                        blended=[score(w@p,y[review]) for w in weights]
                        out.append([fold,seed,budget,policy,base[7],base[8],original,
                                    weights.tolist(),blended])
    assert next(prior,None) is None
    assert digest.hexdigest()==v["selections_sha256"], "acquired records changed"
    return dict(source_sha256=v["source_sha256"],selections_sha256=digest.hexdigest(),rows=out)


def run(a,c,prior_path):
    raw=gzip.decompress(prior_path.read_bytes())
    if hashlib.sha256(raw).hexdigest()!=PRIOR_RAW_SHA:
        raise ValueError("unexpected prior ledger")
    prior=json.loads(raw)
    return dict(scope="matched_previously_inspected_development_not_final",
                prior_raw_sha256=PRIOR_RAW_SHA,menu=MENU,blends=BLENDS,
                columns=("fold","seed","budget","policy","row_cv_choice","group_cv_choice",
                         "single_model_scores","blend_weights","blend_scores"),
                score_columns=("MAE","largest_absolute_error"),
                datasets={"acoustic":run_one("acoustic",a,prior["datasets"]["acoustic"]),
                          "concrete":run_one("concrete",c,prior["datasets"]["concrete"])})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("acoustic_archive",type=Path)
    p.add_argument("concrete_csv",type=Path)
    p.add_argument("--prior",type=Path,default=Path(__file__).with_name("regression-selection-dev.json.gz"))
    args=p.parse_args()
    print(json.dumps(run(args.acoustic_archive,args.concrete_csv,args.prior),sort_keys=True,separators=(",",":"),allow_nan=False))
