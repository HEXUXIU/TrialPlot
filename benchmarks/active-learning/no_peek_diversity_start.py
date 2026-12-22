"""Explore whether feature-only coverage can replace privileged starting answers."""
import json

import numpy as np
from sklearn.datasets import load_digits
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from known_label_start_probe import BUDGETS, SEEDS


def farthest_first(x, count):
    """Return positions in an already permuted pool; first position anchors both arms."""
    if not 1 <= count <= len(x):
        raise ValueError("pick between one and all pool rows")
    chosen = [0]
    nearest = np.full(len(x), np.inf)
    while len(chosen) < count:
        distance = ((x - x[chosen[-1]]) ** 2).sum(axis=1)
        np.minimum(nearest, distance, out=nearest)
        nearest[chosen] = -1
        chosen.append(int(np.argmax(nearest)))
    return np.array(chosen)


def run():
    raw = load_digits()
    x, y = raw.data, (raw.target == 9).astype(int)
    records = []
    with threadpool_limits(limits=1):
        for seed in SEEDS:
            pool, val = train_test_split(np.arange(len(y)), test_size=.25,
                                         stratify=y, random_state=seed)
            order = np.random.default_rng(seed).permutation(pool)
            picks = order[farthest_first(x[order], max(BUDGETS))]
            for n in BUDGETS:
                result = {}
                for name, indices in (("random", order[:n]), ("diversity", picks[:n])):
                    answers = y[indices]  # Read only after the rule commits to its prefix.
                    if len(np.unique(answers)) == 1:
                        pred = np.repeat(answers[0], len(val))
                    else:
                        model = make_pipeline(StandardScaler(), LogisticRegression(
                            max_iter=500, solver="liblinear", random_state=seed))
                        pred = model.fit(x[indices], answers).predict(x[val])
                    result[name] = {"positive_labels": int(answers.sum()),
                                    "balanced_accuracy": float(balanced_accuracy_score(y[val], pred))}
                records.append({"seed": seed, "budget": n, **result})
    return {"digits_positive": 9, "scope": "development_only_same_used_folds", "records": records}


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
