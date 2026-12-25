"""Exploratory second-stage group-CV selection; same labeled rows, more fits."""
import argparse
import hashlib
import json
from pathlib import Path
import random
from time import perf_counter
import numpy as np
from threadpoolctl import threadpool_limits
from sklearn.base import clone
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from building_group_menu import read_energy, fixed_fold, proposed_models, SEEDS, BUDGETS, ENERGY_TARGETS
from agentic_automl.numeric_run import metrics


def models(seed):
    return [("median",DummyRegressor(strategy="median")),
            ("ridge",make_pipeline(StandardScaler(),Ridge(alpha=1.0))),
            ("extra_trees",ExtraTreesRegressor(n_estimators=32,random_state=seed,n_jobs=1)),
            *proposed_models()]


def choose_crossfit(x,y,groups,acquired,validation,review,seed):
    """Fit only acquired labels. Validation and acquired-group CV inform selection."""
    keys=sorted(set(groups[acquired]))
    if len(keys)<2:
        raise ValueError("need at least two acquired groups for group crossfit")
    scores=[]
    fitted=[]
    start=perf_counter()
    for name,prototype in models(seed):
        model=clone(prototype).fit(x[acquired],y[acquired])
        val=metrics(y[validation],model.predict(x[validation]))["mae"]
        fitted.append(model)
        errors=[]
        for key in keys:
            mask=groups[acquired]==key
            train,test=acquired[~mask],acquired[mask]
            hold=clone(prototype).fit(x[train],y[train])
            errors.append(metrics(y[test],hold.predict(x[test]))["mae"])
        score=float(np.mean(errors))
        # Equal weight between independently held validation groups and
        # leave-one-acquired-group mean; chosen before this second probe.
        scores.append(dict(model=name,validation_mae=val,crossfit_mean_group_mae=score,
                           joint_score=(val+score)/2))
    seconds=perf_counter()-start
    baseline=min(range(3),key=lambda i:scores[i]["validation_mae"])
    native_crossfit=min(range(3),key=lambda i:scores[i]["joint_score"])
    expanded_crossfit=min(range(5),key=lambda i:scores[i]["joint_score"])
    choices=dict(base=baseline,native_crossfit=native_crossfit,expanded_crossfit=expanded_crossfit)
    return dict(scores=scores,choices={k:scores[i]["model"] for k,i in choices.items()},
                prediction={k:fitted[i].predict(x[review]) for k,i in choices.items()},
                fitted_group_count=len(keys),fit_count=5*(1+len(keys)),fit_seconds=seconds)


def run(raw):
    records=[]
    with threadpool_limits(limits=1):
        for target in ENERGY_TARGETS:
            x,y,groups=read_energy(raw,target)
            for fold in range(12):
                pool,val,review=fixed_fold(groups,fold)
                for seed in SEEDS:
                    for budget in BUDGETS:
                        acquired=np.asarray(sorted(random.Random(seed).sample(pool.tolist(),budget)))
                        result=choose_crossfit(x,y,groups,acquired,val,review,seed)
                        prediction=result.pop("prediction")
                        scores={k:metrics(y[review],pred,profile=True) for k,pred in prediction.items()}
                        records.append(dict(target=target,fold=fold,seed=seed,budget=budget,
                            acquisition_sha256=hashlib.sha256(acquired.astype("<i8").tobytes()).hexdigest(),
                            **result,**scores))
    return records

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source",type=Path,required=True)
    a=p.parse_args()
    print(json.dumps(dict(scope="second exploratory probe on already inspected development folds; same labeled rows, additional crossfit compute",
                          records=run(a.source.read_bytes())),sort_keys=True,separators=(",",":")))
