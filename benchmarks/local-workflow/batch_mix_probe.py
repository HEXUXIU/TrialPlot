"""Reweight a single held-out confusion table; do not retrain across mixes."""
from fractions import Fraction
import json
import random

from sklearn.linear_model import LogisticRegression


def run(seed=224):
    rng = random.Random(seed)

    def examples(count):
        rows, truth = [], []
        for label in (0, 1):
            rows.extend([rng.gauss(15 + 6 * label, 4)] for _ in range(count))
            truth.extend([label] * count)
        return rows, truth

    train, answer = examples(512)
    model = LogisticRegression(solver="lbfgs").fit(train, answer)
    test, expected = examples(1024)
    predictions = model.predict(test).tolist()
    counts = {label: sum(a == b == label for a, b in zip(expected, predictions, strict=True))
              for label in (0, 1)}
    recalls = [Fraction(counts[label], 1024) for label in (0, 1)]
    scenarios = []
    for percentage in (10, 50, 90):
        large = Fraction(percentage, 100)
        weights = (1 - large, large)
        scenarios.append({
            "large_share": float(large),
            "weighted_accuracy": float(sum(w * r for w, r in zip(weights, recalls, strict=True))),
            "balanced_accuracy": float(sum(recalls) / 2),
            "always_standard_accuracy": float(weights[0]),
            "always_standard_balanced_accuracy": 0.5,
            "large_missed_per_1000_expected": float(1000 * large * (1 - recalls[1])),
        })
    return {"synthetic_only": True, "seed": seed, "held_out_per_class": 1024,
            "standard_correct": counts[0], "large_correct": counts[1], "scenarios": scenarios}


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
