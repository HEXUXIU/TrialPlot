"""Paired acquisition on fixed development folds."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import balanced_accuracy_score
from threadpoolctl import threadpool_limits

from exact_vector_learning_curves import CONFIGS, arff_body, first_per_vector, ids_hash, partition, pinned

BATCH, ROUNDS, SEEDS = 100, 4, (611, 612)


def pick_remaining(policy, model, pool, remaining, batch):
    if not 0 < batch <= len(remaining):
        raise ValueError("batch exceeds remaining pool")
    if policy == "random":
        return remaining[:batch]
    # Reserve half of each later batch from the seeded order. Rank only
    # the remainder so the two halves can never request the same vector.
    if policy == "half_random":
        n = (batch + 1) // 2
        return (remaining[:n] if n == batch else np.concatenate(
            (remaining[:n], pick_remaining("entropy", model, pool, remaining[n:], batch - n))))
    if policy != "entropy":
        raise ValueError("unknown acquisition policy")
    p = model.predict_proba(pool[remaining])
    entropy = -(p * np.log(np.maximum(p, 1e-15))).sum(axis=1)
    return remaining[np.argsort(-entropy, kind="stable")[:batch]]


def acquire(pool, reveal, policy, seed, *, batch=BATCH, rounds=ROUNDS, make_model=None):
    if batch < 1 or rounds < 1 or batch * rounds > len(pool):
        raise ValueError("invalid label budget")
    if make_model is None:
        make_model = lambda: ExtraTreesClassifier(n_estimators=80, n_jobs=1, random_state=seed)
    # This permutation sees only the number of rows, not the labels.
    remaining = np.random.default_rng(seed).permutation(len(pool))
    requested, answers, ledger = [], [], []
    model = None
    for r in range(rounds):
        ids = remaining[:batch] if r == 0 else pick_remaining(policy, model, pool, remaining, batch)
        picked = ids.tolist()
        remaining = remaining[~np.isin(remaining, ids)]
        requested.extend(picked)
        answers.extend(reveal(picked))
        model = make_model().fit(pool[requested], answers)
        ledger.append(dict(requests=len(requested), classes_seen=len(set(answers)),
                           batch_sha256=ids_hash(picked)))
    return model, requested, ledger


def run(dataset, data, *, include_half_random=False):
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
    results = []
    with threadpool_limits(limits=1):
        for k, test_all in enumerate(folds):
            test = first_per_vector(test_all, vectors)
            held_out = set(test_all)
            train = np.asarray(first_per_vector((i for i in range(len(y)) if i not in held_out), vectors))
            if {vectors[i] for i in train} & {vectors[i] for i in test}:
                raise ValueError("vector appears on both sides")
            for seed in SEEDS:
                arms = {}
                order = ("random", "entropy") if (k + seed) % 2 == 0 else ("entropy", "random")
                if include_half_random:
                    # Rotate the extra arm without changing either control's selections.
                    at = (k + seed) % 3
                    order = order[:at] + ("half_random",) + order[at:]
                for policy in order:
                    model, requested, ledger = acquire(X[train], lambda ids: y[train[ids]], policy, seed)
                    pred = model.predict(X[test])
                    arms[policy] = dict(ledger=ledger, test_vectors=len(test),
                                        prediction_sha256=sha256(json.dumps(pred.tolist()).encode()).hexdigest(),
                                        acquired_class_counts=dict(sorted(Counter(y[train[requested]]).items())),
                                        balanced_accuracy=float(balanced_accuracy_score(y[test], pred)))
                if any(a["ledger"][0] != arms["random"]["ledger"][0] for a in arms.values()):
                    raise ValueError("arms have different initial labels")
                results.append(dict(fold=k, seed=seed, order=order, arms=arms))
    return dict(dataset=dataset, development_only=True, batch_size=BATCH, rounds=ROUNDS,
                data_sha256=digest, pairs=results)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dataset", choices=CONFIGS)
    p.add_argument("data", type=Path)
    p.add_argument("--half-random", action="store_true")
    a = p.parse_args()
    print(json.dumps(run(a.dataset, a.data, include_half_random=a.half_random), indent=2))
