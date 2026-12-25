"""Development study: grouped out-of-shape generalization with matched labels.

Pinned public simulation data, no network, no model export, no changed
production defaults. Every model choice only sees acquired/validation answers.
"""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
import random
from time import perf_counter
import numpy as np
from threadpoolctl import threadpool_limits
from sklearn.preprocessing import PolynomialFeatures, StandardScaler, SplineTransformer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline

from agentic_automl.public_data import _convert, ENERGY_TARGETS, ENERGY_FEATURES, ENERGY_GROUP
from agentic_automl.public_trial import DERIVED_PINS
from agentic_automl.numeric_run import fit_menu, metrics

SEEDS=(17,43,71)
BUDGETS=(40,80)


def read_energy(raw,target):
    # Independent pin checks after the source normalization.
    table=_convert("building-energy",target,raw)
    if hashlib.sha256(table).hexdigest()!=DERIVED_PINS[("building-energy",target)]:
        raise ValueError("derived data differs from reviewed snapshot")
    r=csv.DictReader(io.StringIO(table.decode()))
    if r.fieldnames!=[*ENERGY_FEATURES,target,ENERGY_GROUP]:
        raise ValueError("unexpected source roles")
    rows=list(r)
    x=np.asarray([[float(row[k]) for k in ENERGY_FEATURES] for row in rows])
    y=np.asarray([float(row[target]) for row in rows])
    groups=np.asarray([row[ENERGY_GROUP] for row in rows])
    return x,y,groups


def fixed_fold(groups,fold):
    keys=sorted(set(groups))
    if len(keys)!=12 or not 0<=fold<12:
        raise ValueError("expected twelve base shapes and a valid review fold")
    review_key=keys[fold]
    val_keys={keys[(fold+4)%12],keys[(fold+8)%12]}
    review=np.flatnonzero(groups==review_key)
    validation=np.flatnonzero(np.isin(groups,list(val_keys)))
    train=np.flatnonzero(~np.isin(groups,[review_key,*val_keys]))
    if tuple(map(len,(train,validation,review)))!=(576,128,64):
        raise ValueError("unexpected base-shape counts")
    return train,validation,review


def proposed_models():
    # Two fixed additional recipes, no per-fold tuning or target-specific settings.
    return [
        ("quadratic_ridge",make_pipeline(StandardScaler(),
            PolynomialFeatures(degree=2,include_bias=False),StandardScaler(),Ridge(alpha=1.0))),
        ("additive_spline_ridge",make_pipeline(
            SplineTransformer(n_knots=3,degree=2,extrapolation="linear",include_bias=False),
            StandardScaler(),Ridge(alpha=1.0))),
    ]


def choose(x,y,acquired,validation,review,seed):
    # Native production menu and selection remain unchanged.
    start=perf_counter()
    selected,median,base_scores,base_name=fit_menu(x,y,acquired,validation,seed)
    base_fit_seconds=perf_counter()-start
    incumbent_score=min(s["mae"] for s in base_scores)
    picked,picked_name=selected,base_name
    extra_scores=[]
    start=perf_counter()
    for name,model in proposed_models():
        model.fit(x[acquired],y[acquired])
        score=metrics(y[validation],model.predict(x[validation]))
        extra_scores.append(dict(model=name,**score))
        if score["mae"]<incumbent_score: # keep earlier model on tie
            incumbent_score=score["mae"]
            picked,picked_name=model,name
    extra_fit_seconds=perf_counter()-start
    # Review features are used only after both policies have selected.
    base_prediction=selected.predict(x[review])
    expanded_prediction=picked.predict(x[review])
    # Inference-time guard, using acquired covariate extrema only. This
    # policy is exploratory, added after inspecting unguarded scores.
    # It never uses a review answer or marks inside-range as certainty.
    outside=np.any((x[review]<x[acquired].min(axis=0)) |
                   (x[review]>x[acquired].max(axis=0)),axis=1)
    guarded_prediction=np.where(outside,base_prediction,expanded_prediction)
    return dict(base_name=base_name,expanded_name=picked_name,
                base_validation=base_scores,extra_validation=extra_scores,
                base_prediction=base_prediction,
                expanded_prediction=expanded_prediction,guarded_prediction=guarded_prediction,
                guarded_outside_rows=int(outside.sum()),
                median_prediction=median.predict(x[review]),
                base_fit_seconds=base_fit_seconds,extra_fit_seconds=extra_fit_seconds)


def run(raw):
    records=[]
    with threadpool_limits(limits=1):
        for target in ENERGY_TARGETS:
            x,y,groups=read_energy(raw,target)
            for fold in range(12):
                pool,validation,review=fixed_fold(groups,fold)
                for seed in SEEDS:
                    for budget in BUDGETS:
                        acquired=np.asarray(sorted(random.Random(seed).sample(pool.tolist(),budget)))
                        chosen=choose(x,y,acquired,validation,review,seed)
                        # The review answers enter only this scoring block.
                        row=dict(target=target,fold=fold,review_group=str(groups[review[0]]),
                                 seed=seed,budget=budget,training_pool=len(pool),
                                 validation=len(validation),review=len(review),
                                 acquisition_sha256=hashlib.sha256(acquired.astype("<i8").tobytes()).hexdigest())
                        for kind in ("base","expanded","guarded","median"):
                            row[kind]=metrics(y[review],chosen.pop(kind+"_prediction"),profile=True)
                        row.update(chosen)
                        records.append(row)
    return records


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source",type=Path,required=True)
    args=p.parse_args()
    print(json.dumps(dict(scope="grouped development simulations; two targets, three seeds, two budgets, twelve complete shape folds; no field validation",
                          records=run(args.source.read_bytes())),sort_keys=True,separators=(",",":")))

if __name__=="__main__":
    main()
