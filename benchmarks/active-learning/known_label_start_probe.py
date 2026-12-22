"""Development-only paired control for being allowed one known positive at startup."""
import json

import numpy as np
from sklearn.datasets import load_digits
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

BUDGETS = (5, 10, 20)
SEEDS = tuple(range(41, 81))


def label_allocations(order, labels, n):
    random = order[:n]
    if len(np.unique(labels[random])) == 2:
        return random, random
    # Keep n - 1 identical rows. Peek at pool answers only in this oracle arm.
    missing = 1 - labels[random[0]]
    replacement = next(i for i in order[n:] if labels[i] == missing)
    return random, np.r_[random[:-1], replacement]


def run():
    raw = load_digits()
    x, y = raw.data, (raw.target == 9).astype(int)
    result = []
    with threadpool_limits(limits=1):
        for seed in SEEDS:
            pool, val = train_test_split(np.arange(len(y)), test_size=.25,
                                         stratify=y, random_state=seed)
            order = np.random.default_rng(seed).permutation(pool)
            for budget in BUDGETS:
                random, oracle = label_allocations(order, y, budget)
                arms = {}
                for name, rows in (("random_no_peek", random), ("one_known_answer", oracle)):
                    answers = y[rows]
                    if len(np.unique(answers)) == 1:
                        pred = np.repeat(answers[0], len(val))
                    else:
                        model = make_pipeline(StandardScaler(), LogisticRegression(
                            max_iter=500, solver="liblinear", random_state=seed))
                        pred = model.fit(x[rows], answers).predict(x[val])
                    arms[name] = {"positive_labels": int(answers.sum()),
                                  "balanced_accuracy": float(balanced_accuracy_score(y[val], pred))}
                result.append({"seed": seed, "budget": budget,
                               "one_row_replaced": not np.array_equal(random, oracle), **arms})
    return {"digits_positive": 9, "scope": "development_only_repeated_inner_splits", "records": result}


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
