"""Measure label-blind first-batch sensitivity to units on a Wine development task."""
import json

import numpy as np
from sklearn.datasets import load_wine
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from known_label_start_probe import BUDGETS, SEEDS
from no_peek_diversity_start import farthest_first


def prefixes(pool):
    changed = pool.copy()
    changed[:, -1] *= 2.0**-10  # Explicit scale change for proline only.
    return {
        "random": np.arange(max(BUDGETS)),
        "raw": farthest_first(pool, max(BUDGETS)),
        "raw_rescaled": farthest_first(changed, max(BUDGETS)),
        "scaled": farthest_first(StandardScaler().fit_transform(pool), max(BUDGETS)),
        "scaled_rescaled": farthest_first(StandardScaler().fit_transform(changed), max(BUDGETS)),
    }


def run():
    raw = load_wine()
    if raw.feature_names[-1] != "proline":
        raise ValueError("expected proline to be the final feature")
    x, y = raw.data, (raw.target == 2).astype(int)
    records = []
    with threadpool_limits(limits=1):
        for seed in SEEDS:
            pool, val = train_test_split(np.arange(len(y)), test_size=.25,
                                         stratify=y, random_state=seed)
            order = np.random.default_rng(seed).permutation(pool)
            choices = prefixes(x[order])  # No targets or validation features here.
            for budget in BUDGETS:
                row = {"seed": seed, "budget": budget}
                for name, selection in choices.items():
                    p = order[selection[:budget]]
                    answers = y[p]
                    if len(np.unique(answers)) == 1:
                        labels = np.repeat(answers[0], len(val))
                    else:
                        fit = make_pipeline(StandardScaler(), LogisticRegression(
                            solver="liblinear", max_iter=500, random_state=seed))
                        labels = fit.fit(x[p], answers).predict(x[val])
                    row[name] = {"positive_labels": int(answers.sum()),
                                 "balanced_accuracy": float(balanced_accuracy_score(y[val], labels))}
                for name in ("raw", "scaled"):
                    row[name + "_prefix_equal_after_rescaling"] = bool(np.array_equal(
                        choices[name][:budget], choices[name + "_rescaled"][:budget]))
                records.append(row)
    return {"scope": "one_against_rest_wine_development_only", "records": records}


if __name__ == "__main__":
    print(json.dumps(run(), separators=(",", ":")))
