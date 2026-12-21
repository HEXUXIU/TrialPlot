"""Compare label selection policies on the pinned Steel training-only export."""
import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import confusion_matrix
from threadpoolctl import threadpool_limits

from exact_vector_acquisition import acquire
from steel_measurements_dev import PIN, partitions, read_projection

POLICIES = ("random", "entropy", "half_random")
BATCH = 30


def compare(x, y, pool, val, seed):
    if np.intersect1d(pool, val).size or len(set(map(tuple, x[pool])) &
                                                set(map(tuple, x[val]))):
        raise ValueError("a training record or measurement vector overlaps validation")
    arms = {}
    for policy in POLICIES:
        for rounds in (2, 8):
            model, ids, ledger = acquire(x[pool], lambda picked: y[pool[picked]],
                                         policy, seed, batch=BATCH, rounds=rounds)
            tn, fp, fn, tp = map(int, confusion_matrix(y[val], model.predict(x[val]),
                                                       labels=[1, 2]).ravel())
            if tn + fp == 0 or fn + tp == 0:
                raise ValueError("validation requires both classes")
            arms[policy, rounds] = dict(
                policy=policy, labels=len(ids), tn=tn, fp=fp, fn=fn, tp=tp,
                balanced_accuracy=(tn / (tn + fp) + tp / (tp + fn)) / 2,
                batches=ledger,
            )
    short = arms["random", 2]
    for policy in POLICIES:
        a, b = arms[policy, 2], arms[policy, 8]
        if not a["batches"][0] == short["batches"][0] or a["batches"] != b["batches"][:2]:
            raise ValueError("arms must share their first batch and replay nested prefixes")
    return list(arms.values())


def run(raw):
    x, y = read_projection(raw)
    results = []
    with threadpool_limits(limits=1):
        for seed in (43, 44, 45):
            pool, val = partitions(y, seed)
            for row in compare(x, y, pool, val, seed):
                results.append(dict(seed=seed, **row))
    return dict(development_only=True, train_csv_sha256=PIN, batch_size=BATCH, results=results)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("train_only_csv", type=Path)
    a = p.parse_args()
    try:
        print(json.dumps(run(a.train_only_csv.read_bytes()), sort_keys=True, indent=2))
    except (OSError, ValueError) as exc:
        p.exit(2, f"Steel development acquisition: {exc}\n")
