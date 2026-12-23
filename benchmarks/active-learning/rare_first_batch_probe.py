"""Fixed-pool synthetic stress of label-blind coverage, not a benchmark rank."""
import json
import math

import numpy as np
from sklearn.metrics import balanced_accuracy_score
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from native_first_batch_centers import centers, POLICIES
from native_first_batch_fit import fit_one, orders

BUDGET = 20
SEEDS = tuple(range(601, 633))
COUNTS = (10, 40)
CENTERS = {"hidden": (-3.0, 0.2), "separated": (0.0, 5.0)}


def data(rare, placement):
    rng = np.random.default_rng(789)
    means = [(-3., 0.), (3., 0.), CENTERS[placement]]
    def draw(counts):
        x = np.concatenate([rng.normal(center, .65, (n, 2))
                            for center, n in zip(means, counts)])
        y = np.repeat(np.arange(3), counts)
        order = rng.permutation(len(y))
        return x[order], y[order]
    return (*draw((1000, 1000, rare)), *draw((200, 200, 200)))


def uniform_hit_probability(n, rare, budget):
    return 1 - math.comb(n - rare, budget) / math.comb(n, budget)


def run():
    scenarios = {}
    with threadpool_limits(limits=1):
        for rare in COUNTS:
            for placement in CENTERS:
                x, y, test_x, test_y = data(rare, placement)
                scaled = StandardScaler().fit_transform(x)
                records = []
                for seed in SEEDS:
                    choices = [s[:BUDGET] for s in orders(x, scaled, seed)]
                    choices.append(centers(scaled, BUDGET, seed))
                    arms = []
                    for chosen in choices:
                        assert len(chosen) == len(set(chosen)) == BUDGET
                        pred = fit_one(x, y, chosen, test_x)
                        arms.append([int((y[chosen] == 2).sum()),
                                     float((pred[test_y == 2] == 2).mean()),
                                     float(balanced_accuracy_score(test_y, pred))])
                    records.append([seed, *arms])
                scenarios[f"{rare}_{placement}"] = {
                    "pool_rows": len(y), "rare_rows": rare,
                    "uniform_hit_probability": uniform_hit_probability(len(y), rare, BUDGET),
                    "records": records}
    return {"scope": "synthetic_fixed_pool_stress_not_generalization",
            "labels": BUDGET, "columns": ["seed", *POLICIES],
            "arm_values": ["rare_labels", "rare_recall", "balanced_accuracy"],
            "scenarios": scenarios}


if __name__ == "__main__":
    print(json.dumps(run(), separators=(",", ":")))
