"""Measure label-blind first-batch class coverage, without fitting or scoring a model."""
from collections import Counter
from fractions import Fraction
from itertools import combinations
import json
from math import comb

import numpy as np
from sklearn.datasets import load_breast_cancer, load_digits, load_wine
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from no_peek_diversity_start import farthest_first

BUDGETS = (5, 10, 20, 40)
SEEDS = range(501, 629)


def random_full_coverage(counts, budget):
    """Exact probability for a uniform sample without replacement."""
    total = sum(counts)
    if budget < len(counts):
        return Fraction(0)
    favorable = sum((-1)**size * comb(total - sum(omitted), budget)
                     for size in range(len(counts) + 1)
                     for omitted in combinations(counts, size))
    return Fraction(favorable, comb(total, budget))


def measure(x, y):
    pool, _ = train_test_split(np.arange(len(y)), test_size=.25, stratify=y, random_state=43)
    xx, yy = x[pool], y[pool]
    scaled = StandardScaler().fit_transform(xx)
    counts = sorted(Counter(yy).values())
    records = []
    for seed in SEEDS:
        order = np.random.default_rng(seed).permutation(len(xx))
        choices = {
            "uniform": order,
            "raw_farthest": order[farthest_first(xx[order], max(BUDGETS))],
            "scaled_farthest": order[farthest_first(scaled[order], max(BUDGETS))],
        }
        # Only count the answer categories after the complete label-blind order is fixed.
        records.append([seed, *(
            len(set(yy[chosen[:budget]]))
            for chosen in choices.values()
            for budget in BUDGETS
        )])
    return {"pool_class_sizes_sorted": counts,
            "uniform_exact_all": {b: str(random_full_coverage(counts, b)) for b in BUDGETS},
            "records": records}


def main():
    with threadpool_limits(limits=1):
        result = {name: measure(*load(return_X_y=True)) for name, load in
                  [("wine", load_wine), ("digits", load_digits), ("breast_cancer", load_breast_cancer)]}
    print(json.dumps({"budgets": BUDGETS,
                      "columns": ["seed", *(
                          f"{name}_{budget}"
                          for name in ("uniform", "raw_farthest", "scaled_farthest")
                          for budget in BUDGETS
                      )],
                      "datasets": result}, separators=(",", ":")))


if __name__ == "__main__":
    main()
