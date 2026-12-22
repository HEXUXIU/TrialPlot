"""Matched-budget second-batch acquisition in the PenDigits training cohort."""
import argparse
from collections import Counter, deque
import json
from pathlib import Path
from statistics import mean
import warnings

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from pendigits_first_batch_replay import PROTOCOL, SEEDS, score
from pendigits_writer_dev import build, digest, folds, read_training

BATCH = 20


def pick_continuations(x_seed, y_seed, unlabeled):
    """Only seed labels and unlabeled features can affect the continuation."""
    uniform = np.arange(BATCH)
    if len(np.unique(y_seed)) < 2:
        return uniform, uniform, "one_seed_class"
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        try:
            estimator = make_pipeline(StandardScaler(), LogisticRegression(max_iter=500))
            posterior = estimator.fit(x_seed, y_seed).predict_proba(unlabeled)
        except (ValueError, FloatingPointError, ConvergenceWarning) as err:
            return uniform, uniform, type(err).__name__
    entropy = -(posterior * np.log(np.maximum(posterior, 1e-15))).sum(axis=1)
    return uniform, np.argsort(-entropy, kind="stable")[:BATCH], None


def coverage(seed_labels, extra_labels):
    """Diagnostic only: count support after the selection has been made."""
    initial, extra = set(seed_labels), set(extra_labels)
    return {"classes_total": len(initial | extra), "classes_new": len(extra - initial)}


def closest_mean(reference, chosen):
    distance = np.linalg.norm(reference[:, None, :] - chosen[None, :, :], axis=-1)
    return float(distance.min(axis=1).mean())


def geometry(seed_features, remaining, uniform, entropy):
    """Compare both arms on exactly the same unselected feature rows."""
    reference = np.ones(len(remaining), dtype=bool)
    reference[np.union1d(uniform, entropy)] = False
    if not reference.any():
        raise ValueError("geometry needs common unselected rows")
    transform = StandardScaler().fit(seed_features)
    seed = transform.transform(seed_features)
    features = transform.transform(remaining)
    common = features[reference]
    mean_distance = {"seed": closest_mean(common, seed)}
    for arm, offsets in (("uniform", uniform), ("entropy", entropy)):
        mean_distance[arm] = closest_mean(common, np.vstack((seed, features[offsets])))
    return {"reference_rows": int(reference.sum()), "mean_nearest_distance": mean_distance}


def pick_writer_balanced(start_groups, remaining_groups, batch=BATCH):
    """Use collection metadata only; least represented writers get first pick."""
    counts = Counter(start_groups)
    queues = {}
    for i, writer in enumerate(remaining_groups):
        queues.setdefault(writer, deque()).append(i)
    if not 0 <= batch <= len(remaining_groups):
        raise ValueError("batch exceeds remaining records")
    selected = []
    for _ in range(batch):
        writer = min(queues, key=lambda w: (counts[w], queues[w][0]))
        queue = queues[writer]
        selected.append(queue.popleft())
        counts[writer] += 1
        if not queue:
            del queues[writer]
    return np.asarray(selected, dtype=np.intp)


def run(archive, *, coverage_diagnostic=False, geometry_diagnostic=False, writer_balance=False):
    registry = json.loads(PROTOCOL.read_text())
    if build(archive) != registry:
        raise ValueError("development folds differ from frozen ledger")
    rows, writers = read_training(archive)
    data = np.asarray(rows)
    records = []
    with threadpool_limits(limits=1):
        for f, held in enumerate(folds(writers)):
            held_set = set(held)
            pool = [i for i in range(len(rows)) if i not in held_set]
            if (digest(pool) != registry["outer_folds"][f]["ordered_pool_sha256"] or
                    digest(held) != registry["outer_folds"][f]["ordered_evaluation_sha256"]):
                raise ValueError("runtime split differs from frozen ledger")
            test = data[list(held)]
            for seed in SEEDS:
                ordered = np.random.default_rng(seed).permutation(pool)
                start, rest = ordered[:BATCH], ordered[BATCH:]
                keep, uncertain, fallback = pick_continuations(data[start, :-1], data[start, -1],
                                                               data[rest, :-1])
                row = {"fold": f, "seed": seed, "shared_seed_sha256": digest(start),
                       "fallback": fallback, "continuation_overlap": len(set(keep) & set(uncertain))}
                for name, selected in (("uniform", keep), ("entropy", uncertain)):
                    chosen = np.r_[start, rest[selected]]
                    if len(chosen) != 2 * BATCH or len(set(chosen)) != len(chosen):
                        raise ValueError("non-matching unique annotation budget")
                    row[name] = score(data[:, :-1], data[:, -1], chosen, test[:, :-1], test[:, -1])
                if coverage_diagnostic:
                    row["coverage"] = {
                        arm: coverage(data[start, -1], data[rest[selection], -1])
                        for arm, selection in (("uniform", keep), ("entropy", uncertain))
                    }
                if geometry_diagnostic:
                    row["geometry"] = geometry(data[start, :-1], data[rest, :-1], keep, uncertain)
                if writer_balance:
                    seed_writers = [writers[i] for i in start]
                    pool_writers = [writers[i] for i in rest]
                    extra = pick_writer_balanced(seed_writers, pool_writers)
                    chosen = np.r_[start, rest[extra]]
                    if len(chosen) != 2 * BATCH or len(set(chosen)) != len(chosen):
                        raise ValueError("non-matching unique annotation budget")
                    row["writer_balanced"] = score(data[:, :-1], data[:, -1], chosen, test[:, :-1], test[:, -1])
                    row["writer_coverage"] = {
                        arm: len(set(seed_writers) | {pool_writers[i] for i in offsets})
                        for arm, offsets in (("uniform", keep), ("writer_balanced", extra))
                    }
                records.append(row)
    return {"scope": "writer_separated_development_official_training_cohort",
            "archive_sha256": registry["source_archive_sha256"], "labels_per_batch": BATCH,
            "records": records, "summary": summarize(records)}


def summarize(records):
    folds_present = sorted({row["fold"] for row in records})
    by_fold = [{a: mean(r[a]["balanced_accuracy"] for r in records if r["fold"] == f)
                for a in ("uniform", "entropy")} for f in folds_present]
    return {"by_fold": by_fold,
            "equal_fold_means": {a: mean(f[a] for f in by_fold) for a in ("uniform", "entropy")},
            "entropy_wins_pairs": sum(r["entropy"]["balanced_accuracy"] > r["uniform"]["balanced_accuracy"]
                                      for r in records),
            "fallbacks": sum(r["fallback"] is not None for r in records),
            "failures": {a: sum(r[a]["failure"] is not None for r in records)
                         for a in ("uniform", "entropy")}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--coverage-diagnostic", action="store_true",
                        help="record class coverage after selection; never used as a selection input")
    parser.add_argument("--geometry-diagnostic", action="store_true",
                        help="compare coverage of the same unselected feature rows after selection")
    parser.add_argument("--writer-balance", action="store_true",
                        help="add an arm using writer metadata but no additional preselection labels")
    args = parser.parse_args()
    out = run(args.archive, coverage_diagnostic=args.coverage_diagnostic,
              geometry_diagnostic=args.geometry_diagnostic, writer_balance=args.writer_balance)
    print(json.dumps(out, separators=(",", ":")))
