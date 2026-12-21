"""Two distinct parcel goals on invented data; not a physical simulator."""
import json

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import balanced_accuracy_score


def route_rule(x):
    return x[:, :3].max(axis=1) > 60


def opening_rule(x):
    # Longest dimension is lengthwise. Two cross sections can be rotated.
    short, middle, _ = np.sort(x[:, :3], axis=1).T
    return (short > 25) | (middle > 30)


def sample(seed, n):
    rng = np.random.default_rng(seed)
    x = np.column_stack((rng.uniform(35, 80, n), rng.uniform(16, 38, n),
                         rng.uniform(12, 32, n), rng.integers(0, 2, n)))
    short, middle, _ = np.sort(x[:, :3], axis=1).T
    # Fourth column: rough packing condition as recorded by the operator.
    # The unobserved term represents inconsistent handling, not instrument data.
    surcharge = 4 * x[:, 3] + rng.normal(0, 1.75, n)
    jam = (short + surcharge > 25) | (middle + surcharge > 30)
    return x, {"policy_route": route_rule(x), "observed_jam": jam}


def run(seeds=range(16)):
    results = []
    for seed in seeds:
        train, targets = sample(2 * seed, 500)
        probe, heldout = sample(2 * seed + 1, 1600)
        for goal, truth in heldout.items():
            fitted = HistGradientBoostingClassifier(
                max_iter=60, max_leaf_nodes=15, early_stopping=False, random_state=seed
            ).fit(train, targets[goal])
            for name, prediction in (
                ("sixty_cm_rule", route_rule(probe)),
                ("opening_rule", opening_rule(probe)),
                ("trained_tree", fitted.predict(probe)),
            ):
                results.append(dict(seed=seed, goal=goal, method=name,
                                    balanced_accuracy=float(balanced_accuracy_score(truth, prediction)),
                                    false_negatives=int(np.count_nonzero(truth & ~prediction)),
                                    false_positives=int(np.count_nonzero(~truth & prediction))))
    return results


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, sort_keys=True))
