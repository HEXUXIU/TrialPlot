"""Development probe: choose a numerical recipe without buying validation answers."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold, KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from airfoil_design_dev import read_source as airfoil
from concrete_regression_dev import read_source as concrete
from energy_regression_dev import choices

MENU = ("median", "ridge", "extra_trees")
SEEDS = (2901, 2902, 2903, 2904)
BUDGETS = (12, 24, 48)
POLICIES = ("uniform", "centers")


def predict(recipe, x, y, evaluation, seed):
    if recipe == "median":
        return np.full(len(evaluation), np.median(y))
    if recipe == "ridge":
        model = make_pipeline(StandardScaler(), Ridge(alpha=1.0))
    elif recipe == "extra_trees":
        model = ExtraTreesRegressor(n_estimators=32, random_state=seed, n_jobs=1)
    else:
        raise ValueError("unknown recipe")
    return model.fit(x, y).predict(evaluation)


def selection(x, y, groups, seed, *, grouped):
    """Return fixed menu choice based solely on acquired records and labels."""
    if grouped:
        if np.unique(groups).size < 3:
            raise ValueError("three distinct acquired groups required")
        folds = GroupKFold(3).split(x, groups=groups)
    else:
        folds = KFold(3, shuffle=True, random_state=seed).split(x)
    # Pool absolute errors by observation; do not weight small folds equally.
    errors = np.empty((len(MENU), len(y)))
    seen = np.zeros(len(y), dtype=int)
    shared = 0
    for fit, val in folds:
        assert not np.intersect1d(fit, val).size
        overlap=np.isin(groups[val],np.unique(groups[fit]))
        shared += int(overlap.sum())
        if grouped:
            assert not overlap.any()
        seen[val] += 1
        for i, recipe in enumerate(MENU):
            errors[i, val] = np.abs(predict(recipe, x[fit], y[fit], x[val], seed)-y[val])
    if not (seen==1).all() or not np.isfinite(errors).all():
        raise ValueError("invalid out-of-fold error ledger")
    scores = errors.mean(axis=1)
    return int(np.argmin(scores)), scores, shared


def run_one(name, path):
    reader = airfoil if name == "acoustic" else concrete
    x, y, groups = reader(path)
    rows, splits = [], []
    digest = hashlib.sha256()
    with threadpool_limits(limits=1):
        for fold,(pool, review) in enumerate(GroupKFold(5).split(x, groups=groups)):
            assert not np.intersect1d(groups[pool],groups[review]).size
            assert not np.intersect1d(pool,review).size
            splits.append([fold,len(pool),len(review),len(np.unique(groups[pool])),len(np.unique(groups[review]))])
            for seed in SEEDS:
                for budget in BUDGETS:
                    for policy, chosen in zip(POLICIES, choices(x[pool],groups[pool],budget,seed)[:2]):
                        q=pool[chosen]
                        assert len(np.unique(q))==budget and not np.intersect1d(q,review).size
                        digest.update(np.asarray(q,dtype="<i8").tobytes())
                        row_choice,row_cv,row_overlap=selection(x[q],y[q],groups[q],seed,grouped=False)
                        group_choice,group_cv,group_overlap=selection(x[q],y[q],groups[q],seed,grouped=True)
                        # Both choices are committed before predicting outer review.
                        # Full fits for unselected recipes quantify fixed baselines
                        # and an explicitly retrospective, impossible oracle.
                        outer=[float(np.abs(predict(recipe,x[q],y[q],x[review],seed)-y[review]).mean())
                               for recipe in MENU]
                        rows.append([fold,seed,budget,policy,len(np.unique(groups[q])),row_overlap,group_overlap,
                                     row_choice,group_choice,row_cv.tolist(),group_cv.tolist(),outer])
    return dict(source_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                selections_sha256=digest.hexdigest(),outer_splits=splits,rows=rows)


def run(a,c):
    return dict(scope="previously_inspected_development_sources_not_final_assessment",
                seeds=SEEDS,budgets=BUDGETS,menu=MENU,policies=POLICIES,
                columns=("fold","seed","total_acquired_answers","policy","acquired_groups",
                         "row_cv_shared_group_records","group_cv_shared_group_records",
                         "row_choice_index","group_choice_index","row_cv_mae","group_cv_mae",
                         "outer_mae_all_recipes"),
                datasets={"acoustic":run_one("acoustic",a),"concrete":run_one("concrete",c)})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("acoustic_archive",type=Path)
    p.add_argument("concrete_csv",type=Path)
    args=p.parse_args()
    print(json.dumps(run(args.acoustic_archive,args.concrete_csv),sort_keys=True,separators=(",",":"),allow_nan=False))
