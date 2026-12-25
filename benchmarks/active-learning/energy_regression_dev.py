"""Continuous-target development probe: same simulated geometry vs new geometry."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import zipfile

import numpy as np
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold, KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from native_first_batch_centers import centers

SHA256 = "499441eee27929a4b00417f58fd8c63c9cc14b8a71520cd0dd27fcb626738351"
SEEDS = tuple(range(901, 909))
BUDGETS = (12, 24, 48)
POLICIES = ("uniform", "centers", "geometry_balanced")


def read_archive(path):
    # Pinned real source; the workbook has trailing formatted but empty cells.
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != SHA256:
        raise ValueError("unexpected Energy Efficiency archive checksum")
    # This research-only dependency is not needed to reject an unknown archive.
    try:
        import openpyxl
    except ImportError:
        raise ValueError("install openpyxl to read the pinned research workbook") from None
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        book = openpyxl.load_workbook(io.BytesIO(z.read("ENB2012_data.xlsx")),
                                      read_only=True, data_only=True)
        try:
            rows = list(book.active.values)
        finally:
            book.close()
    if tuple(rows[0][:10]) != tuple([f"X{i}" for i in range(1, 9)] + ["Y1", "Y2"]):
        raise ValueError("unexpected energy columns")
    values = []
    for row in rows[1:]:
        if all(v is None for v in row):
            continue
        if any(v is not None for v in row[10:]) or any(type(v) not in (int, float) for v in row[:10]):
            raise ValueError("unexpected energy measurement")
        values.append(row[:10])
    data = np.asarray(values, dtype=float)
    if data.shape != (768, 10) or not np.isfinite(data).all() or len(np.unique(data[:, :8], axis=0)) != 768:
        raise ValueError("unexpected energy data shape or duplicate measurement")
    # X1–X5 are the five building-geometry measurements (orientation,
    # glazing area and distribution are X6–X8).
    _, group, counts = np.unique(data[:, :5], axis=0, return_inverse=True, return_counts=True)
    if len(counts) != 12 or not (counts == 64).all():
        raise ValueError("unexpected number of geometry families")
    return data[:, :8], data[:, 8:], group


def choices(raw, groups, budget, seed):
    """All three methods see only candidate input measurements, never targets."""
    if not 1 <= budget <= len(raw) or len(groups) != len(raw):
        raise ValueError("invalid candidate budget or geometry groups")
    order = np.random.default_rng(seed).permutation(len(raw))
    uniform = order[:budget]
    scaled = StandardScaler().fit_transform(raw[order])
    representative = order[centers(scaled, budget, seed)]
    # Round robin by first appearance of each geometry in the common shuffled order.
    buckets = {}
    for i in order:
        buckets.setdefault(groups[i], []).append(i)
    selected = []
    for depth in range(max(map(len, buckets.values()))):
        for bucket in buckets.values():
            if depth < len(bucket):
                selected.append(bucket[depth])
                if len(selected) == budget:
                    return uniform, representative, np.array(selected)
    raise AssertionError("not enough records")


def evaluate(x, y, query, review, seed):
    fit_x, fit_y = x[query], y[query]
    ridge = make_pipeline(StandardScaler(), Ridge(alpha=1.0))
    trees = ExtraTreesRegressor(n_estimators=32, random_state=seed, n_jobs=1)
    predictions = [np.broadcast_to(np.median(fit_y, axis=0), (len(review), 2)),
                   ridge.fit(fit_x, fit_y).predict(x[review]),
                   trees.fit(fit_x, fit_y).predict(x[review])]
    metrics = []
    for pred in predictions:
        error = pred - y[review]
        metrics.append([np.round(np.abs(error).mean(axis=0), 6).tolist(),
                        np.round(np.sqrt((error**2).mean(axis=0)), 6).tolist()])
    return metrics


def run(path, split_only=None):
    x, y, groups = read_archive(path)
    out, split_details, digest = [], [], hashlib.sha256()
    with threadpool_limits(limits=1):
        for split, folds in (("row", KFold(4, shuffle=True, random_state=43).split(x)),
                             ("geometry", GroupKFold(4).split(x, groups=groups))):
            if split_only is not None and split != split_only:
                continue
            for fold, (pool, review) in enumerate(folds):
                shared = np.intersect1d(groups[pool], groups[review])
                if np.intersect1d(pool, review).size or (split == "geometry" and shared.size):
                    raise AssertionError("leaked review")
                split_details.append([split, fold, len(pool), len(review),
                                      np.unique(groups[review]).tolist(), shared.tolist()])
                for seed in SEEDS:
                    for budget in BUDGETS:
                        arms = []
                        for chosen in choices(x[pool], groups[pool], budget, seed):
                            query = pool[chosen]
                            assert len(set(query)) == budget and not np.intersect1d(query, review).size
                            digest.update(np.asarray(query, dtype="<i8").tobytes())
                            arms.append([len(np.unique(groups[query])), *evaluate(x, y, query, review, seed)])
                        out.append([split, fold, seed, budget, *arms])
    return {"scope": "development_simulated_building_shapes_not_measured_buildings",
            "archive_sha256": SHA256, "targets": ["heating_load", "cooling_load"],
            "columns": ["split", "fold", "seed", "labels", *POLICIES],
            "arm_values": ["geometries_seen", "median", "ridge", "extra_trees"],
            "score_decimal_places": 6,
            "model_values": ["mean_absolute_error_by_target", "root_mean_squared_error_by_target"],
            "splits": split_details, "records": out, "query_sha256": digest.hexdigest()}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    p.add_argument("--split", choices=("row", "geometry"), help="write only one review objective")
    args = p.parse_args()
    print(json.dumps(run(args.archive, args.split), separators=(",", ":")))
