"""Matched-budget development probe: diversify only among uncertain rows."""
import hashlib
import json

import numpy as np
from sklearn.datasets import load_digits, load_wine
from sklearn.metrics import balanced_accuracy_score
from threadpoolctl import threadpool_limits

from agentic_automl.core import fit_candidates, prepare_splits, query

DATASETS = [
    ("digits", load_digits, 40, 200, (20, 80)),
    ("wine", load_wine, 15, 55, (5, 20)),
]
SEEDS = range(301, 311)
METHODS = ("random", "entropy", "critic", "entropy_spread")


def spread(ranked, Z, n):
    """Take the highest-entropy row, then farthest from its chosen neighbors."""
    candidates = ranked[: min(4 * n, len(ranked))]
    vectors = Z[candidates]
    distance = np.full(len(candidates), np.inf)
    take = []
    index = 0
    for _ in range(n):
        take.append(candidates[index])
        delta = vectors - vectors[index]
        distance = np.minimum(distance, np.einsum("ij,ij->i", delta, delta))
        distance[index] = -np.inf
        # Stable order resolves exact ties in favor of higher entropy.
        index = int(np.argmax(distance))
    return np.asarray(take)


def key(ids):
    return hashlib.sha256(np.asarray(ids, dtype="<i8").tobytes()).hexdigest()


def probe(load, initial, budget, batches, *, distance_noise=0, methods=METHODS):
    X0, y0 = load(return_X_y=True)
    result = []
    for seed in SEEDS:
        X, y, labels, _, pool, val, test, _ = prepare_splits(X0, y0, seed)
        rng = np.random.default_rng(seed)
        start = np.array([rng.choice(pool[y[pool] == c]) for c in labels])
        remaining = np.setdiff1d(pool, start)
        start = np.r_[start, rng.choice(remaining, size=initial-len(start), replace=False)]
        available = np.setdiff1d(pool, start)
        # Fixed per record, generated independently of the split and target.
        # Nonzero only in the nuisance-feature experiment, never in the model.
        noise = (np.random.default_rng([54321, seed]).standard_normal((len(X), distance_noise))
                 if distance_noise else None)
        for batch in batches:
            for method in methods:
                chosen, options = start.copy(), available.copy()
                fresh_random = np.random.default_rng(seed)
                while True:
                    model, _, _ = fit_candidates(X[chosen], y[chosen], X[val], y[val], ("logistic",), seed)
                    if len(chosen) == budget:
                        break
                    n = min(batch, budget - len(chosen))
                    U = X[options]
                    if method == "entropy_spread":
                        ranked = query(model, U, X[val], y[val], "entropy", len(U), fresh_random)
                        geometry = model.named_steps["standardscaler"].transform(U)
                        if noise is not None:
                            geometry = np.column_stack((geometry, noise[options]))
                        take = spread(ranked, geometry, n)
                    else:
                        take = query(model, U, X[val], y[val], method, n, fresh_random)
                    chosen = np.r_[chosen, options[take]]
                    options = np.delete(options, take)
                assert len(set(chosen)) == budget and set(chosen) <= set(pool)
                result.append({"seed": seed, "batch": batch, "method": method,
                               "balanced_accuracy": balanced_accuracy_score(y[test], model.predict(X[test])),
                               "initial_sha256": key(start), "acquired_sha256": key(chosen),
                               "test_sha256": key(test), "validation_labels": len(val)})
    return result


def summarize(records, batches):
    result = {}
    for batch in batches:
        by_method = {m: np.array([x["balanced_accuracy"] for x in records
                                 if x["batch"] == batch and x["method"] == m]) for m in METHODS}
        delta = by_method["entropy_spread"] - by_method["entropy"]
        rng = np.random.default_rng(2601)
        boot = delta[rng.integers(len(delta), size=(10000, len(delta)))].mean(axis=1)
        result[batch] = {"mean_balanced_accuracy": {m: float(v.mean()) for m, v in by_method.items()},
                         "spread_minus_entropy_pp": float(100 * delta.mean()),
                         "spread_minus_entropy_paired_split_ci_pp": (100*np.quantile(boot, [.025, .975])).tolist(),
                         "spread_beats_entropy": int((delta > 0).sum())}
    return result


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        for name, load, initial, budget, batch in DATASETS:
            records = probe(load, initial, budget, batch)
            print(json.dumps({"dataset": name, "initial": initial, "budget": budget,
                              "summary": summarize(records, batch), "runs": records}), flush=True)
