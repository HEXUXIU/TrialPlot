"""Development comparison: one pool-only cluster representative per label slot."""
import json

import numpy as np
from sklearn.cluster import KMeans
from sklearn.datasets import load_digits, load_wine
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from native_first_batch_fit import BUDGETS, SEEDS, fit_one, orders

POLICIES = ("uniform", "raw_farthest", "scaled_farthest", "scaled_cluster_centers")


def enough_distinct(x, budget):
    """A prefix can certify feasibility; only a full scan can reject it."""
    if len(x) > 2 * budget and len(np.unique(x[:2 * budget], axis=0)) >= budget:
        return True
    return len(np.unique(x, axis=0)) >= budget


def centers(x, budget, seed):
    return _centers(x, budget, seed, enough_distinct)


def _centers(x, budget, seed, distinct_guard):
    # A fixed size is a requirement, not a reason to quietly request fewer labels.
    if budget < 1 or budget > len(x):
        raise ValueError("budget must fit the pool")
    if not distinct_guard(x, budget):
        raise ValueError("too few distinct predictors for the requested clusters")
    # Use only unlabelled pool measurements; no answers or evaluation rows.
    km = KMeans(n_clusters=budget, n_init=1, random_state=seed, max_iter=100)
    assignments = km.fit_predict(x)
    chosen = []
    for cluster in range(budget):
        members = np.flatnonzero(assignments == cluster)
        if not len(members):
            raise ValueError("empty cluster, no representative")
        residuals = x[members] - km.cluster_centers_[cluster]
        chosen.append(members[np.einsum("ij,ij->i", residuals, residuals).argmin()])
    return np.array(chosen, dtype=np.intp)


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
                previous = orders(raw, scaled, seed)
                for budget in BUDGETS:
                    selected = [s[:budget] for s in previous] + [centers(scaled, budget, seed)]
                    arms = []
                    for chosen in selected:
                        assert len(chosen) == len(set(chosen)) == budget
                        pred = fit_one(raw, labels, chosen, x[dev])
                        arms.append([int(len(np.unique(labels[chosen]))),
                                     float(balanced_accuracy_score(y[dev], pred))])
                    records.append([seed, budget, *arms])
            result[name] = records
    return {"scope": "development_reused_fixed_split_no_final_claim",
            "columns": ["seed", "training_labels", *POLICIES],
            "arm_values": ["classes_seen", "development_balanced_accuracy"],
            "results": result}


if __name__ == "__main__":
    print(json.dumps(run(), separators=(",", ":")))
