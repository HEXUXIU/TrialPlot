"""Synthetic development stress test; no external data or product behavior."""

import json

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import balanced_accuracy_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer


def sample(seed, n, regime):
    rng = np.random.default_rng(seed)
    signal = rng.normal(size=n)
    meter = rng.normal(size=n)
    answer = (signal + 0.45 * meter + 0.85 * rng.normal(size=n) > 0).astype(int)
    u = rng.random(n)
    # Measurement practice follows the answer in one workshop, is unrelated
    # to it in another, and follows it in the opposite direction in a third.
    rate = {
        "same": np.where(answer == 1, 0.75, 0.10),
        "neutral": np.full(n, 0.425),
        "reversed": np.where(answer == 1, 0.10, 0.75),
    }[regime]
    missing = u < rate
    meter[missing] = np.nan
    return np.column_stack((signal, meter)), answer


def first_column(x):
    return x[:, :1]


def models(seed):
    # Median value itself can become a shortcut for a sufficiently flexible
    # tree. The median-only comparator is not a missingness-blind control.
    def trees():
        return HistGradientBoostingClassifier(
            max_iter=60, max_leaf_nodes=15, early_stopping=False, random_state=seed
        )
    return {
        "omit_meter": make_pipeline(FunctionTransformer(first_column), trees()),
        "median": make_pipeline(SimpleImputer(strategy="median"), trees()),
        "median_plus_flag": make_pipeline(
            SimpleImputer(strategy="median", add_indicator=True), trees()
        ),
        "native_missing": trees(),
    }


def run(seeds=range(20)):
    results = []
    for seed in seeds:
        x, y = sample(3 * seed, 1600, "same")
        # Holdout regimes share the same underlying examples and uniforms,
        # so variation within a seed comes only from the missingness rule.
        holdouts = {r: sample(3 * seed + 1, 2400, r)
                    for r in ("same", "neutral", "reversed")}
        for policy, model in models(seed).items():
            model.fit(x, y)
            for regime, (test_x, test_y) in holdouts.items():
                pred = model.predict(test_x)
                results.append({
                    "seed": seed, "policy": policy, "regime": regime,
                    "balanced_accuracy": float(balanced_accuracy_score(test_y, pred)),
                })
    return results


if __name__ == "__main__":
    print(json.dumps(run(), sort_keys=True, indent=2))
