"""Build development folds for pinned public data, keeping exact inputs together."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path

from audit_openml_car import arff_body, pinned
import audit_openml_letter as letter
import audit_openml_magic as magic


def partition(features, labels, n_folds):
    if len(features) != len(labels) or not features or n_folds < 2:
        raise ValueError("need aligned nonempty inputs and at least two folds")
    groups = defaultdict(list)
    for i, row in enumerate(features):
        if not all(map(isfinite, row)):
            raise ValueError("predictors must be finite")
        groups[row].append(i)

    by_class = defaultdict(list)
    for rows in groups.values():
        y = labels[rows[0]]
        if any(labels[i] != y for i in rows):
            raise ValueError("identical predictors have conflicting labels")
        by_class[y].append(rows)
    if len(by_class) < 2 or any(len(g) < n_folds for g in by_class.values()):
        raise ValueError("each class needs at least one distinct vector per fold")

    folds = [[] for _ in range(n_folds)]
    for y in sorted(by_class):
        class_counts = [0] * n_folds
        # Larger groups first; choose the least represented class, then total size.
        for rows in sorted(by_class[y], key=lambda rows: (-len(rows), rows[0])):
            k = min(range(n_folds), key=lambda k: (class_counts[k], len(folds[k]), k))
            folds[k].extend(rows)
            class_counts[k] += len(rows)
    return [sorted(rows) for rows in folds]


def run(dataset, data):
    if dataset == "letter":
        digest, size, start, width = letter.DATA, 720419, 0, 17
    elif dataset == "magic":
        digest, size, start, width = magic.DATA, 1580808, 1, 12
    else:
        raise ValueError("unknown dataset")
    rows = arff_body(pinned(data, digest, size))
    if any(len(row) != width for row in rows):
        raise ValueError("unexpected row width")
    features = [tuple(map(float, row[start:-1])) for row in rows]
    labels = [row[-1] for row in rows]
    folds = partition(features, labels, 3)
    universe = set(range(len(rows)))
    if sorted(i for fold in folds for i in fold) != list(range(len(rows))):
        raise ValueError("folds do not cover each record exactly once")
    summary = []
    for fold in folds:
        test = set(fold)
        if {features[i] for i in test} & {features[i] for i in universe - test}:
            raise ValueError("identical predictors cross the partition")
        summary.append({
            "test_rows": len(fold),
            "distinct_test_vectors": len({features[i] for i in fold}),
            "class_counts": dict(sorted(Counter(labels[i] for i in fold).items())),
            "test_ids_sha256": sha256(json.dumps(fold, separators=(",", ":")).encode()).hexdigest(),
        })
    return {
        "dataset": dataset, "openml_data_sha256": digest, "rows": len(rows),
        "development_only": True, "folds": summary,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dataset", choices=("letter", "magic"))
    p.add_argument("data", type=Path)
    a = p.parse_args()
    try:
        print(json.dumps(run(a.dataset, a.data), indent=2))
    except (ValueError, OSError) as exc:
        p.exit(1, f"Cannot build development folds: {exc}\n")
