"""Matched first-batch development folds on two non-handwriting measurements."""
import argparse
import json

import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from agentic_automl.sources import acquire_seeds, SEEDS_SHA256
from native_first_batch_centers import centers, POLICIES
from native_first_batch_fit import BUDGETS, fit_one, orders

SEEDS = tuple(range(701, 709))


def measure(x, y):
    if len(np.unique(x, axis=0)) != len(x):
        raise ValueError("duplicate predictors require a grouped split study")
    records = []
    for fold, (pool, dev) in enumerate(StratifiedKFold(
            n_splits=5, shuffle=True, random_state=43).split(x, y)):
        raw, labels = x[pool], y[pool]
        scaled = StandardScaler().fit_transform(raw)
        for seed in SEEDS:
            previous = orders(raw, scaled, seed)
            for budget in BUDGETS:
                selections = [s[:budget] for s in previous] + [centers(scaled, budget, seed)]
                arms = []
                for chosen in selections:
                    assert len(chosen) == len(set(chosen)) == budget
                    pred = fit_one(raw, labels, chosen, x[dev])
                    arms.append([len(np.unique(labels[chosen])),
                                 float(balanced_accuracy_score(y[dev], pred))])
                records.append([fold, seed, budget, *arms])
    return {"rows": len(x), "features": x.shape[1], "records": records}


def run():
    x, y, _ = acquire_seeds()
    with threadpool_limits(limits=1):
        return {"scope": "development_cv_not_final_or_clinical_validation",
                "seed_data_sha256": SEEDS_SHA256,
                "columns": ["fold", "seed", "labels", *POLICIES],
                "arm_values": ["classes_seen", "development_balanced_accuracy"],
                "results": {"uci_seeds": measure(x,y),
                            "breast_cancer": measure(*load_breast_cancer(return_X_y=True))}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--allow-public-data", action="store_true")
    if not parser.parse_args().allow_public_data:
        parser.error("UCI Seeds requires explicit --allow-public-data")
    print(json.dumps(run(), separators=(",", ":")))
