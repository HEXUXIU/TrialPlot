"""Development-only test of one fixed mixture, without paying to label three candidates."""
import json

import numpy as np
from sklearn.datasets import load_digits, load_wine
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from native_first_batch_fit import BUDGETS, SEEDS, fit_one, orders


def mix(orderings, budget):
    """Round-robin three feature-only orderings, skipping already planned rows."""
    seen = set()
    chosen = []
    streams = [iter(ordering) for ordering in orderings]
    while len(chosen) < budget:
        size = len(chosen)
        for stream in streams:
            for index in stream:
                if index not in seen:
                    seen.add(index)
                    chosen.append(index)
                    break
            if len(chosen) == budget:
                return np.array(chosen, dtype=int)
        if len(chosen) == size:
            raise ValueError("not enough distinct examples")
    return np.array(chosen, dtype=int)


def run():
    results = {}
    with threadpool_limits(limits=1):
        for name, loader in (("digits", load_digits), ("wine", load_wine)):
            x, y = loader(return_X_y=True)
            pool, dev = train_test_split(np.arange(len(y)), test_size=.25,
                                         stratify=y, random_state=43)
            raw, labels = x[pool], y[pool]
            scaled = StandardScaler().fit_transform(raw)
            records = []
            for seed in SEEDS[:32]:
                uniform, farthest, normalized = orders(raw, scaled, seed)
                chosen = mix((uniform, farthest, normalized), max(BUDGETS))
                for budget in BUDGETS:
                    arms = []
                    for prefix in (uniform[:budget], chosen[:budget]):
                        predictions = fit_one(raw, labels, prefix, x[dev])
                        score = balanced_accuracy_score(y[dev], predictions)
                        arms.append([int(len(np.unique(labels[prefix]))), float(score)])
                    records.append([seed, budget, *arms, int(np.intersect1d(
                        uniform[:budget], chosen[:budget]).size)])
            results[name] = records
    return {"scope": "development_reused_fixed_split_no_final_claim",
            "columns": ["seed", "unique_training_labels_per_arm", "uniform", "round_robin",
                        "overlapping_labeled_rows"],
            "arm_values": ["classes_seen", "development_balanced_accuracy"],
            "results": results}


if __name__ == "__main__":
    print(json.dumps(run(), separators=(",", ":")))
