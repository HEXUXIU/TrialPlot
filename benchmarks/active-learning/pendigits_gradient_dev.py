"""Replay frozen acquisition policies on existing writer-disjoint PenDigits folds."""
import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import balanced_accuracy_score
from threadpoolctl import threadpool_limits

from gradient_logdet_dev import METHODS, SEEDS, choice, fit, fingerprint
from pendigits_first_batch_centers import ARCHIVE_SHA256, folds, read_training

INITIAL, BUDGET, BATCHES = 40, 200, (20, 80)


def original_choice(method, model, x, n, rng):
    entries = 0
    if model is not None and method.startswith("gradient_"):
        entries = (n-1) * (len(x) if method == "gradient_badge" else min(4*n, len(x)))
    return choice(method, model, x, n, rng), entries


def fold_probe(x, y, pool, review, fold, seeds=SEEDS,
               methods=METHODS, select=original_choice):
    if set(pool) & set(review):
        raise ValueError("sample crosses role boundary")
    rows = []
    for seed in seeds:
        order = np.random.default_rng(seed).permutation(pool)
        start = order[:INITIAL]
        eligible = order[INITIAL:]
        for batch in BATCHES:
            for method in methods:
                chosen, options = start.copy(), eligible.copy()
                rng = np.random.default_rng(seed + 2**32)
                fallback = fits = entries = 0
                while True:
                    model = fit(x[chosen], y[chosen], seed)
                    fits += model is not None
                    if len(chosen) == BUDGET:
                        break
                    n = min(batch, BUDGET - len(chosen))
                    if model is None:
                        fallback += n
                    take, cost = select(method, model, x[options], n, rng)
                    entries += cost
                    chosen = np.r_[chosen, options[take]]
                    options = np.delete(options, take)
                if len(set(chosen)) != BUDGET or not set(chosen) <= set(pool):
                    raise AssertionError("budget or partition changed")
                prediction = (np.repeat(y[chosen[0]], len(review)) if model is None
                              else model.predict(x[review]))
                rows.append(dict(fold=fold, seed=seed, batch=batch, method=method,
                                 initial_classes=int(len(np.unique(y[start]))),
                                 final_classes=int(len(np.unique(y[chosen]))),
                                 fallback_labels=fallback, fits=fits,
                                 implicit_gram_entries=entries,
                                 training_labels=len(chosen), validation_labels_used=0,
                                 review_count=len(review),
                                 balanced_accuracy=float(balanced_accuracy_score(y[review], prediction)),
                                 initial_sha256=fingerprint(start),
                                 acquired_sha256=fingerprint(chosen),
                                 review_sha256=fingerprint(review)))
    return rows


def run(archive, methods=METHODS, select=original_choice):
    data, writers = read_training(archive)
    table = np.asarray(data)
    writers = np.asarray(writers)
    records = []
    with threadpool_limits(limits=1):
        for fold, indices in enumerate(folds(writers)):
            review = np.asarray(indices)
            pool = np.setdiff1d(np.arange(len(table)), review)
            if set(writers[pool]) & set(writers[review]):
                raise ValueError("writer crosses role boundary")
            records.extend(fold_probe(table[:, :-1], table[:, -1], pool, review, fold, methods=methods, select=select))
    return dict(scope="reused_development_writer_folds_official_training_only",
                archive_sha256=ARCHIVE_SHA256, initial=INITIAL, budget=BUDGET,
                batches=BATCHES, seeds=SEEDS, records=records)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    print(json.dumps(run(parser.parse_args().archive), sort_keys=True, separators=(",", ":")))
