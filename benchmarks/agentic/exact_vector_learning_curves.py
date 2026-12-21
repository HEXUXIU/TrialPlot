"""Fixed equal-label development curves on two pinned, grouped public splits."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import balanced_accuracy_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from exact_vector_dev_folds import arff_body, letter, magic, partition, pinned

BUDGETS = (400, 1600)
CONFIGS = {"letter": (letter.DATA, 720419, 0), "magic": (magic.DATA, 1580808, 1)}


def ids_hash(ids):
    return sha256(json.dumps(list(ids), separators=(",", ":")).encode()).hexdigest()


def first_per_vector(indices, vectors):
    representatives = {}
    for i in indices:
        representatives.setdefault(vectors[i], i)
    return list(representatives.values())


def labeled_sets(train, labels, seed, budgets=BUDGETS):
    rng = np.random.default_rng(seed)
    classes = sorted({labels[i] for i in train})
    pools = {y: rng.permutation([i for i in train if labels[i] == y]).tolist() for y in classes}
    result = []
    for n in budgets:
        quota, remainder = divmod(n, len(classes))
        k = [quota + (i < remainder) for i in range(len(classes))]
        if any(len(pools[y]) < count for y, count in zip(classes, k)):
            raise ValueError("label budget cannot fill its fixed class quotas")
        result.append(sorted(i for y, count in zip(classes, k) for i in pools[y][:count]))
    return result


def run(dataset, data):
    digest, size, start = CONFIGS[dataset]
    expected = json.loads(Path(__file__).with_name(f"{dataset}-exact-vector-dev-folds.json")
                          .read_text(encoding="utf-8"))
    records = arff_body(pinned(data, digest, size))
    vectors = [tuple(map(float, row[start:-1])) for row in records]
    labels = [row[-1] for row in records]
    X, y = np.asarray(vectors), np.asarray(labels)
    folds = partition(vectors, labels, 3)
    if [ids_hash(fold) for fold in folds] != [f["test_ids_sha256"] for f in expected["folds"]]:
        raise ValueError("development folds do not match the pin")
    result = []
    with threadpool_limits(limits=1):
        for k, test_all in enumerate(folds):
            test = first_per_vector(test_all, vectors)
            held_out = set(test_all)
            train = first_per_vector((i for i in range(len(y)) if i not in held_out), vectors)
            if {vectors[i] for i in train} & {vectors[i] for i in test}:
                raise ValueError("vector appears on both sides")
            seed = 331 + k
            for chosen in labeled_sets(train, labels, seed):
                models = {
                    "scaled_5nn": make_pipeline(StandardScaler(), KNeighborsClassifier(5, n_jobs=1)),
                    "extra_trees": ExtraTreesClassifier(n_estimators=80, n_jobs=1, random_state=seed),
                }
                scores = {}
                for name, model in models.items():
                    model.fit(X[chosen], y[chosen])
                    predictions = model.predict(X[test])
                    scores[name] = float(balanced_accuracy_score(y[test], predictions))
                result.append(dict(fold=k, seed=seed, labels=len(chosen),
                                   chosen_ids_sha256=ids_hash(chosen), test_vectors=len(test),
                                   balanced_accuracy=scores))
    return dict(dataset=dataset, development_only=True, data_sha256=digest, records=result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dataset", choices=CONFIGS)
    p.add_argument("data", type=Path)
    a = p.parse_args()
    print(json.dumps(run(a.dataset, a.data), indent=2))
