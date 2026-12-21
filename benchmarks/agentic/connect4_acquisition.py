"""Develop on a third task without changing the fixed selection rules."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import balanced_accuracy_score
from threadpoolctl import threadpool_limits

from audit_openml_connect4 import DATA, SPLITS, arff_body, geometry, pinned
from connect4_train_probe import ROW_COUNT, encode_board
from exact_vector_acquisition import BATCH, ROUNDS, SEEDS, acquire
from exact_vector_learning_curves import ids_hash

FOLDS = (0, 1, 2)
POLICIES = ("random", "entropy", "half_random")


def select_folds(rows, count, folds=FOLDS):
    parts = {k: {"TRAIN": set(), "TEST": set()} for k in folds}
    for kind, row, repeat, fold in rows:
        if repeat != "0" or int(fold) not in parts:
            continue
        i = int(row)
        group = parts[int(fold)]
        if kind not in group or not 0 <= i < count or i in group[kind]:
            raise ValueError("invalid or repeated fold record")
        group[kind].add(i)
    seen_test = set()
    for k, group in parts.items():
        train, test = group["TRAIN"], group["TEST"]
        if (not train or not test or train & test or len(train | test) != count
                or seen_test & test):
            raise ValueError("invalid split coverage")
        seen_test.update(test)
        yield k, sorted(train), sorted(test)


def run(data, splits):
    records = arff_body(pinned(data, DATA, 5811167))
    if len(records) != ROW_COUNT or any(len(r) != 43 or r[-1] not in {"0", "1", "2"} for r in records):
        raise ValueError("invalid board data")
    stats = geometry(["".join(r[:-1]) for r in records])
    if stats["distinct_mirror_pairs"] or stats["unique_boards"] != len(records):
        raise ValueError("identical or reflected boards")
    X = np.asarray([encode_board(row[:-1]) for row in records], dtype=np.float32)
    y = np.asarray([row[-1] for row in records])
    results = []
    with threadpool_limits(limits=1):
        for fold, fit, test in select_folds(arff_body(pinned(splits, SPLITS, 10630601)), len(y)):
            fit_X, fit_y = X[fit], y[fit]
            for i, seed in enumerate(SEEDS):
                shift = (fold + i) % len(POLICIES)
                order = POLICIES[shift:] + POLICIES[:shift]
                arms = {}
                # Finish acquisition for every arm before measuring any arm.
                fitted = {p: acquire(fit_X, lambda ids: fit_y[ids], p, seed) for p in order}
                for p, (model, ids, ledger) in fitted.items():
                    pred = model.predict(X[test])
                    arms[p] = dict(ledger=ledger, accuracy=float(
                        balanced_accuracy_score(y[test], pred)),
                        prediction_sha256=ids_hash(map(int, pred)),
                        acquired_class_counts=dict(sorted(Counter(fit_y[ids]).items())))
                if any(a["ledger"][0] != arms["random"]["ledger"][0] for a in arms.values()):
                    raise ValueError("initial label batches differ")
                results.append(dict(fold=fold, seed=seed, order=order, test_rows=len(test), arms=arms))
    return dict(development_only=True, task_id=146195, data_sha256=DATA, split_sha256=SPLITS,
                batch_size=BATCH, rounds=ROUNDS, pairs=results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "splits"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    print(json.dumps(run(args.data, args.splits), indent=2))
