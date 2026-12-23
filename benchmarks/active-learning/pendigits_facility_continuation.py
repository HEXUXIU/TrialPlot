"""Compare fixed continuation policies on disjoint development writers only."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import balanced_accuracy_score, pairwise_distances
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from pendigits_first_batch_centers import ARCHIVE_SHA256, folds, read_training
from facility_lazy import lazy_batch
from mixed_sequential import next_batch
from native_first_batch_centers import centers
from native_first_batch_fit import SEEDS, fit_one
from sequential_first_batch import BUDGETS, trajectory

POLICIES = ("uniform", "entropy", "remaining_centers", "marginal_coverage", "one_shot_centers")


def run(archive):
    rows, writers = read_training(archive)
    table = np.asarray(rows)
    writers = np.asarray(writers)
    records, geometry = [], []
    digest = hashlib.sha256()
    with threadpool_limits(limits=1):
        for fold, held_indices in enumerate(folds(writers)):
            mask = np.ones(len(rows), dtype=bool)
            mask[list(held_indices)] = False
            if set(writers[mask]) & set(writers[~mask]):
                raise ValueError("writer crosses evaluation boundary")
            pool, held = table[mask], table[list(held_indices)]
            raw, labels = pool[:, :-1], pool[:, -1]
            dev_x, dev_y = held[:, :-1], held[:, -1]
            scaled = StandardScaler().fit_transform(raw)
            dist = pairwise_distances(scaled, metric="euclidean")
            scans = []
            def marginal(model, remain, size):
                picked, count = lazy_batch(dist, remain, size)
                scans.append(count)
                return picked
            for seed in SEEDS[:8]:
                order = np.random.default_rng(seed).permutation(len(raw))
                initial = centers(scaled, 10, seed)
                def acquire(indices):
                    return labels[indices]
                def uniform(model, remain, size):
                    return order[np.isin(order, remain)][:size]
                arms = [
                    trajectory(raw, acquire, dev_x, initial, order, uniform),
                    trajectory(raw, acquire, dev_x, initial, order),
                    trajectory(raw, acquire, dev_x, initial, order,
                               next_batch(raw, scaled, order, seed, "coverage")),
                    trajectory(raw, acquire, dev_x, initial, order, marginal),
                ]
                one_shot = []
                for budget in BUDGETS:
                    picked = centers(scaled, budget, seed)
                    one_shot.append((picked, len(np.unique(acquire(picked))),
                                     fit_one(raw, labels, picked, dev_x)))
                for i, budget in enumerate(BUDGETS):
                    result = [fold, seed, budget]
                    if i == 0:
                        assert all(np.array_equal(initial, arm[i][0])
                                   for arm in [*arms, one_shot])
                    for arm in [*arms, one_shot]:
                        picked, count, pred = arm[i]
                        assert len(picked) == len(set(picked)) == budget
                        digest.update(picked.astype("<i8").tobytes())
                        result.append([count, float(balanced_accuracy_score(dev_y, pred)),
                                       float(dist[picked].min(axis=0).mean())])
                    records.append(result)
            geometry.append({"fold": fold, "pool_rows": len(raw), "review_rows": len(held),
                             "distance_table_bytes": dist.nbytes, "marginal_candidate_scans": scans})
            del dist
    return {"scope": "reused_development_writer_folds_official_training_only",
            "archive_sha256": ARCHIVE_SHA256, "columns": ["fold", "seed", "labels", *POLICIES],
            "arm_values": ["classes_seen", "development_balanced_accuracy", "pool_mean_nearest_distance"],
            "choice_sha256": digest.hexdigest(), "geometry": geometry, "records": records}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()
    print(json.dumps(run(args.archive), separators=(",", ":")))
