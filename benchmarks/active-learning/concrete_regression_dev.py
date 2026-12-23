"""Development-only stress test of repeated numeric observations and new mixtures."""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path

import numpy as np
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold, KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from energy_regression_dev import choices

SHA256 = "8d4b15b6fc68cd932d745cbd663d5ceae66dd54422e99c1e4865f2936ab7e2af"
COLUMNS = ("Cement", "Blast Furnace Slag", "Fly Ash", "Water", "Superplasticizer",
           "Coarse Aggregate", "Fine Aggregate", "Age", "Concrete compressive strength")
SEEDS = tuple(range(1001, 1009))
BUDGETS = (12, 24, 48)


def read_source(path):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != SHA256:
        raise ValueError("unexpected Concrete Compressive Strength source checksum")
    reader = csv.reader(io.StringIO(raw.decode("utf-8"), newline=""))
    if tuple(next(reader)) != COLUMNS:
        raise ValueError("unexpected concrete columns")
    data = np.array([list(map(float, row)) for row in reader], dtype=float)
    if data.shape != (1030, 9) or not np.isfinite(data).all():
        raise ValueError("unexpected concrete records")
    x, y = data[:, :8], data[:, 8]
    # These are exact ingredient vectors, not measured specimen or batch IDs.
    _, groups = np.unique(x[:, :7], axis=0, return_inverse=True)
    if len(np.unique(groups)) != 427:
        raise ValueError("unexpected ingredient mixture count")
    return x, y, groups


def repeat_audit(x, y):
    _, inverse, counts = np.unique(x, axis=0, return_inverse=True, return_counts=True)
    repeated_ids = np.flatnonzero(counts > 1)
    labels = [y[inverse == i] for i in repeated_ids]
    spreads = [float(np.ptp(v)) for v in labels]
    # For an identical input, one deterministic prediction minimizes sum
    # of absolute errors at any median; worst absolute error >= range/2.
    total_min_abs = sum(float(np.abs(v - np.median(v)).sum()) for v in labels)
    max_spread = max(spreads, default=0.)
    return {"records": len(x), "distinct_vectors": len(counts),
            "repeated_vectors": len(repeated_ids),
            "records_in_repeated_vectors": int(counts[repeated_ids].sum()),
            "excess_records": len(x)-len(counts),
            "repeated_vectors_with_different_answers": sum(s > 0 for s in spreads),
            "max_same_vector_answer_spread_mpa": round(max_spread, 6),
            "deterministic_worst_error_lower_bound_mpa": round(max_spread/2, 6),
            "minimum_sum_absolute_error_on_observed_repeats_mpa": round(total_min_abs, 6),
            "observed_table_mae_lower_bound_mpa": round(total_min_abs/len(x), 6)}


def evaluate(x, y, query, review, seed):
    fit_x, fit_y = x[query], y[query]
    ridge = make_pipeline(StandardScaler(), Ridge(alpha=1.0))
    trees = ExtraTreesRegressor(n_estimators=32, random_state=seed, n_jobs=1)
    predicted = [np.full(len(review), np.median(fit_y)),
                 ridge.fit(fit_x, fit_y).predict(x[review]),
                 trees.fit(fit_x, fit_y).predict(x[review])]
    return [[round(float(np.mean(abs(p-y[review]))), 6),
             round(float(np.sqrt(np.mean((p-y[review])**2))), 6)]
            for p in predicted]


def run(path):
    x, y, groups = read_source(path)
    output, splits, digest = [], [], hashlib.sha256()
    with threadpool_limits(limits=1):
        for method, folds in (
            ("row", KFold(5, shuffle=True, random_state=43).split(x)),
            ("mixture", GroupKFold(5).split(x, groups=groups)),
        ):
            for fold, (pool, review) in enumerate(folds):
                shared = set(groups[pool]) & set(groups[review])
                shared_records = sum(g in shared for g in groups[review])
                known_x = set(map(tuple, x[pool]))
                exact_records = sum(tuple(row) in known_x for row in x[review])
                assert not np.intersect1d(pool, review).size
                if method == "mixture":
                    assert not shared and not exact_records
                splits.append([method, fold, len(pool), len(review), len(shared), shared_records, exact_records])
                for seed in SEEDS:
                    for budget in BUDGETS:
                        arms = []
                        for chosen in choices(x[pool], groups[pool], budget, seed):
                            query = pool[chosen]
                            assert len(set(query)) == budget and not np.intersect1d(query, review).size
                            digest.update(np.asarray(query, dtype="<i8").tobytes())
                            arms.append([len(np.unique(groups[query])),
                                         len(np.unique(x[query], axis=0)), *evaluate(x, y, query, review, seed)])
                        output.append([method, fold, seed, budget, *arms])
    return {"scope": "development_only_exact_ingredient_mixtures_not_specimen_identity",
            "source_sha256": SHA256, "target": "compressive_strength_mpa",
            "audit": repeat_audit(x, y),
            "columns": ["split", "fold", "seed", "labels", "uniform", "centers", "mixture_balanced"],
            "split_columns": ["split", "fold", "pool_records", "review_records", "shared_mixtures",
                              "review_records_in_shared_mixtures", "review_records_with_exact_pool_vector"],
            "arm_values": ["mixtures_seen", "distinct_vectors", "median", "ridge", "extra_trees"],
            "model_values": ["mae_mpa", "rmse_mpa"], "score_decimal_places": 6,
            "splits": splits, "records": output, "query_sha256": digest.hexdigest()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path)
    args = parser.parse_args()
    print(json.dumps(run(args.csv), sort_keys=True, separators=(",", ":"), allow_nan=False))
