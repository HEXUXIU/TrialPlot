"""Frozen transfer probe for numerical blending on a new civilian measurement table."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import time
import zipfile

import joblib
import numpy as np
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from energy_regression_dev import choices
from regression_selection_dev import selection, MENU, BUDGETS, POLICIES
from regression_blend_dev import score

SHA="aa52b68f88c4bb552187a53ef4c5753fa178f6a36035a3771c5bc04e078487ac"
SEEDS=(3101,3102,3103,3104)


def read_source(path):
    raw=path.read_bytes()
    if hashlib.sha256(raw).hexdigest()!=SHA:
        raise ValueError("unexpected Yacht archive")
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        a=np.loadtxt(io.BytesIO(z.read("yacht_hydrodynamics.data")))
    if a.shape!=(308,7) or not np.isfinite(a).all():
        raise ValueError("unexpected Yacht measurement table")
    x,y=a[:,:6],a[:,6]
    _,g,c=np.unique(x[:,:5],axis=0,return_inverse=True,return_counts=True)
    if len(c)!=22 or not (c==14).all() or len(np.unique(x,axis=0))!=308:
        raise ValueError("unexpected repeated inputs or groups")
    return x,y,g


def serialized_bytes(obj):
    b=io.BytesIO()
    joblib.dump(obj,b,compress=0)
    return len(b.getvalue())


def fitted_models(x,y,seed):
    return (make_pipeline(StandardScaler(),Ridge(alpha=1.)).fit(x,y),
            ExtraTreesRegressor(n_estimators=32,random_state=seed,n_jobs=1).fit(x,y))


def timing(models, x, seed):
    ridge,trees=models
    functions=(ridge.predict,trees.predict,lambda x: .5*(ridge.predict(x)+trees.predict(x)))
    # Use ordinary warm estimator calls; not process startup, transport,
    # file reading or training. Counterbalance 12 rounds for each batch.
    rng=np.random.default_rng(seed)
    result=[]
    for batch in (x[:1],x):
        for fn in functions:
            fn(batch)
        samples=[]
        for _ in range(12):
            ms=[0]*len(functions)
            for i in rng.permutation(len(functions)):
                start=time.perf_counter_ns()
                for _ in range(3):
                    functions[i](batch)
                ms[i]=(time.perf_counter_ns()-start)/3/1e6
            samples.append(ms)
        result.append([len(batch),samples])
    return result


def run(path,measure=False):
    x,y,g=read_source(path)
    rows,splits,times=[],[],[]
    digest=hashlib.sha256()
    with threadpool_limits(limits=1):
        for fold,(pool,review) in enumerate(GroupKFold(5).split(x,groups=g)):
            assert not np.intersect1d(g[pool],g[review]).size
            splits.append([fold,len(pool),len(review),len(np.unique(g[pool])),len(np.unique(g[review]))])
            for seed in SEEDS:
                for budget in BUDGETS:
                    for policy,chosen in zip(POLICIES,choices(x[pool],g[pool],budget,seed)[:2]):
                        q=pool[chosen]
                        assert len(np.unique(q))==budget and not np.intersect1d(q,review).size
                        digest.update(np.asarray(q,dtype="<i8").tobytes())
                        r,rc,ro=selection(x[q],y[q],g[q],seed,grouped=False)
                        c,gc,go=selection(x[q],y[q],g[q],seed,grouped=True)
                        models=fitted_models(x[q],y[q],seed)
                        ridge,trees=models
                        pa,pb=ridge.predict(x[review]),trees.predict(x[review])
                        predictions=[np.full(len(review),np.median(y[q])),pa,pb,.5*(pa+pb)]
                        scores=[score(p,y[review]) for p in predictions]
                        sizes=[serialized_bytes(obj) for obj in (float(np.median(y[q])),ridge,trees,models)]
                        rows.append([fold,seed,budget,policy,r,c,len(np.unique(g[q])),ro,go,
                                     rc.tolist(),gc.tolist(),scores,sizes])
                        if measure and seed==SEEDS[0]:
                            times.append([fold,budget,policy,timing(models,x[review],seed)])
    ledger=dict(scope="new_civilian_yacht_measurement_development_not_final",
                source_sha256=SHA,menu=(*MENU,"equal_learned"),seeds=SEEDS,
                budgets=BUDGETS,policies=POLICIES,query_sha256=digest.hexdigest(),
                columns=("fold","seed","budget","policy","row_choice","group_choice",
                         "acquired_groups","row_cv_shared_records","group_cv_shared_records",
                         "row_cv_mae","group_cv_mae","scores","uncompressed_joblib_bytes"),
                scores=("MAE","largest_absolute_error"),splits=splits,rows=rows)
    return ledger,times


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive",type=Path)
    p.add_argument("--timing",type=Path)
    args=p.parse_args()
    ledger,times=run(args.archive,args.timing is not None)
    if args.timing:
        args.timing.write_text(json.dumps(dict(order=("ridge","extra_trees","equal_learned"),
                                              units="ms_per_warm_prediction_call",cases=times),
                                         sort_keys=True,separators=(",",":"),allow_nan=False)+"\n")
    print(json.dumps(ledger,sort_keys=True,separators=(",",":"),allow_nan=False))
