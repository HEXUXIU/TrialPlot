"""Matched-budget second-batch acquisition in the PenDigits training cohort."""
import argparse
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


def run(archive, *, coverage_diagnostic=False):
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
    args = parser.parse_args()
    print(json.dumps(run(args.archive, coverage_diagnostic=args.coverage_diagnostic), separators=(",", ":")))
