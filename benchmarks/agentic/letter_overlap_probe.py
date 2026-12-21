"""Development-only matched-size training ablation on the UCI ordered split."""
from argparse import ArgumentParser
from collections import Counter
from fractions import Fraction
import csv
import io
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import sklearn
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.neighbors import KNeighborsClassifier

from audit_openml_car import pinned
from audit_openml_letter import UCI

SEEDS = (711, 712, 713, 714, 715)


def metrics(truth, predicted):
    supports = Counter(truth)
    hits = Counter(y for y, p in zip(truth, predicted, strict=True) if y == p)
    score = sum(Fraction(hits[y], n) for y, n in supports.items()) / len(supports)
    return {"correct": sum(hits.values()), "examples": len(truth),
            "balanced_accuracy": float(score)}


def split_controls(x, y, boundary, rng):
    keys = set(map(tuple, x[boundary:]))
    shared = np.array([tuple(row) in keys for row in x[:boundary]])
    clean = np.flatnonzero(~shared)
    removed = np.flatnonzero(shared)
    # Preserve every shared row in the empirical comparator. Equalize
    # training count and class histogram by removing other rows instead.
    drops = [rng.choice(clean[y[clean] == y[i]], size=count, replace=False)
             for i, count in _label_representatives(y, removed)]
    matched = np.setdiff1d(np.arange(boundary), np.concatenate(drops) if drops else [])
    if Counter(y[clean]) != Counter(y[matched]):
        raise ValueError("unmatched training class counts")
    shared_keys = {tuple(x[i]) for i in removed}
    return clean, matched, np.array([tuple(row) in shared_keys for row in x[boundary:]])


def _label_representatives(y, indices):
    first = {}
    for i in indices:
        first.setdefault(y[i], i)
    return [(first[label], count) for label, count in sorted(Counter(y[indices]).items())]


def run(path):
    with ZipFile(io.BytesIO(pinned(path, UCI, 387167))) as archive:
        rows = list(csv.reader(io.StringIO(archive.read("letter-recognition.data").decode("ascii"))))
    x = np.array([r[1:] for r in rows], dtype=np.float64)
    y = np.array([r[0] for r in rows])
    boundary = 16000
    truth = y[boundary:]
    results = []
    for seed in SEEDS:
        clean, matched, seen = split_controls(x, y, boundary, np.random.default_rng(seed))
        if (len(x), x.shape[1], len(truth), int(seen.sum())) != (20000, 16, 4000, 380):
            raise ValueError("unexpected archive shape or test overlap")
        for name, build in (
            ("1nn", lambda: KNeighborsClassifier(n_neighbors=1, algorithm="brute", n_jobs=1)),
            ("extra_trees", lambda: ExtraTreesClassifier(n_estimators=80, n_jobs=1, random_state=seed)),
        ):
            arms = {}
            for label, chosen in (("purge_shared", clean), ("keep_shared", matched)):
                predicted = build().fit(x[chosen], y[chosen]).predict(x[boundary:])
                arms[label] = {"all": metrics(truth, predicted),
                               "previously_seen": metrics(truth[seen], predicted[seen]),
                               "previously_unseen": metrics(truth[~seen], predicted[~seen])}
            results.append({"seed": seed, "model": name, "train_rows_per_arm": len(clean), **arms})
    return {"data_sha256": UCI, "numpy": np.__version__, "scikit_learn": sklearn.__version__,
            "results": results}


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("uci_zip", type=Path)
    print(json.dumps(run(parser.parse_args().uci_zip), indent=2))
