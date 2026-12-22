"""Development-only check of whether label-blind first-batch coverage predicts accuracy."""
import json

import numpy as np
from sklearn.datasets import load_digits, load_wine
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from native_class_coverage import SEEDS, farthest_first

BUDGETS = (10, 20, 40)
POLICIES = ("uniform", "raw_farthest", "scaled_farthest")


def orders(raw, scaled, seed):
    order = np.random.default_rng(seed).permutation(len(raw))
    return (order, order[farthest_first(raw[order], max(BUDGETS))],
            order[farthest_first(scaled[order], max(BUDGETS))])


def fit_one(x, y, selected, eval_x):
    seen = np.unique(y[selected])
    if len(seen) == 1:
        return np.repeat(seen[0], len(eval_x))
    # Same fit for every arm, with scaling learned only from the selected examples.
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=500))
    return model.fit(x[selected], y[selected]).predict(eval_x)


def run():
    result = {}
    with threadpool_limits(limits=1):
        for name, loader in (("digits", load_digits), ("wine", load_wine)):
            x, y = loader(return_X_y=True)
            pool, dev = train_test_split(np.arange(len(y)), test_size=.25,
                                         stratify=y, random_state=43)
            raw, labels = x[pool], y[pool]
            scaled = StandardScaler().fit_transform(raw)
            records = []
            for seed in SEEDS[:32]:
                selections = orders(raw, scaled, seed)
                for b in BUDGETS:
                    arms = []
                    for selection in selections:
                        chosen = selection[:b]
                        pred = fit_one(raw, labels, chosen, x[dev])
                        arms.append([len(np.unique(labels[chosen])),
                                     float(balanced_accuracy_score(y[dev], pred))])
                    records.append([seed, b, *arms])
            result[name] = records
    return {"scope": "development_reused_fixed_split_no_final_claim",
            "columns": ["seed", "training_labels", *POLICIES],
            "arm_values": ["classes_seen", "development_balanced_accuracy"],
            "results": result}


if __name__ == "__main__":
    print(json.dumps(run(), separators=(",", ":")))
