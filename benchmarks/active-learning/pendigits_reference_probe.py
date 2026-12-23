"""Price approximate coverage with fewer reference columns, not fewer candidates."""
import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter_ns

import numpy as np
from sklearn.metrics import balanced_accuracy_score, pairwise_distances
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from pendigits_first_batch_centers import ARCHIVE_SHA256, folds, read_training
from facility_lazy import lazy_batch
from native_first_batch_centers import centers
from native_first_batch_fit import SEEDS
from sequential_first_batch import trajectory, BUDGETS

WIDTHS = (256, 1024, None)


def run(archive):
    rows, writers = read_training(archive)
    rows, writers = np.asarray(rows), np.asarray(writers)
    records, timing, digests = [], [], [hashlib.sha256() for _ in WIDTHS]
    with threadpool_limits(limits=1):
        for fold, held in enumerate(folds(writers)):
            mask = np.ones(len(rows), dtype=bool)
            mask[list(held)] = False
            assert not set(writers[mask]) & set(writers[~mask])
            pool, evaluation = rows[mask], rows[list(held)]
            x, y = pool[:, :-1], pool[:, -1]
            eval_x, eval_y = evaluation[:, :-1], evaluation[:, -1]
            scaled = StandardScaler().fit_transform(x)
            # Fixed label-blind nested reference samples; shared across
            # starts within each development fold, independent of labels.
            perm = np.random.default_rng(24681 + fold).permutation(len(x))
            common = [(seed, centers(scaled, 10, seed),
                       np.random.default_rng(seed).permutation(len(x))) for seed in SEEDS[:8]]
            by_arm = {}
            for arm in (range(len(WIDTHS)) if fold % 2 == 0 else reversed(range(len(WIDTHS)))):
                width = WIDTHS[arm]
                refs = np.arange(len(x)) if width is None else np.sort(perm[:width])
                start = perf_counter_ns()
                # The identical full-table kernel is retained for the full arm.
                dist = (pairwise_distances(scaled, metric="euclidean") if width is None else
                        pairwise_distances(scaled, scaled[refs], metric="euclidean"))
                prepare_ns = perf_counter_ns() - start
                stage = []
                for seed, initial, order in common:
                    selection = []
                    def continuation(model, remain, n):
                        t = perf_counter_ns()
                        pick, scans = lazy_batch(dist, remain, n)
                        selection.append([n, scans, perf_counter_ns() - t])
                        return pick
                    history = trajectory(x, lambda i: y[i], eval_x, initial, order, continuation)
                    for budget, (picked, classes, pred) in zip(BUDGETS, history, strict=True):
                        assert len(picked) == len(set(picked)) == budget
                        digests[arm].update(picked.astype("<i8").tobytes())
                        # Same full-pool objective for all arms, computed
                        # without allocating a full distance table.
                        coverage = pairwise_distances(scaled[picked], scaled).min(axis=0).mean()
                        stage.append([fold, seed, budget, classes, float(balanced_accuracy_score(eval_y,pred)),
                                      float(coverage)])
                    timing.append([fold, seed, arm, *selection])
                by_arm[arm] = stage
                timing.append([fold, -1, arm, len(refs), int(dist.nbytes), prepare_ns])
                del dist
            for aligned in zip(*(by_arm[i] for i in range(len(WIDTHS))), strict=True):
                assert all(r[:3] == aligned[0][:3] for r in aligned)
                records.append([*aligned[0][:3], *[r[3:] for r in aligned]])
    return {"scope": "reused_development_writer_folds_official_training_only",
            "archive_sha256": ARCHIVE_SHA256, "reference_seed_base": 24681,
            "columns": ["fold", "seed", "labels", "reference_256", "reference_1024", "full"],
            "arm_values": ["classes_seen", "development_balanced_accuracy", "full_pool_mean_nearest_distance"],
            "choice_sha256": [d.hexdigest() for d in digests], "records": records,
            "timing_columns": ["fold", "seed_or_minus1_for_prepare", "arm_index",
                               "[batch_size,candidate_rows_evaluated,ns] for each continuation OR reference_count,table_bytes,prepare_ns"],
            "timing": timing}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    args = p.parse_args()
    print(json.dumps(run(args.archive), separators=(",", ":")))
