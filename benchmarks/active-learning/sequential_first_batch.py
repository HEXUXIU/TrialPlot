"""Matched cold starts followed by the same entropy acquisition, development only."""
import argparse
import hashlib
import json

import numpy as np
from sklearn.datasets import load_digits, load_wine
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from agentic_automl.core import query
from agentic_automl.sources import acquire_seeds, SEEDS_SHA256
from native_first_batch_centers import centers, POLICIES
from native_first_batch_fit import orders, SEEDS

BUDGETS = (10, 20, 40)


def trajectory(raw, acquire, dev_x, initial, fallback_order, continuation=None):
    """The only pool-answer access is through acquire(selected_indices)."""
    selected = np.empty(0, dtype=int)
    labels = []
    history = []
    next_rows = np.asarray(initial, dtype=int)
    for i, budget in enumerate(BUDGETS):
        if len(next_rows) != budget - len(selected) or len(next_rows) != len(set(next_rows)):
            raise ValueError("invalid unique label increment")
        if np.intersect1d(selected, next_rows).size or np.any(next_rows < 0) or np.any(next_rows >= len(raw)):
            raise ValueError("invalid or previously acquired row")
        answers = list(acquire(next_rows))
        if len(answers) != len(next_rows):
            raise ValueError("label response count does not match request")
        labels.extend(answers)
        selected = np.r_[selected, next_rows]
        seen = np.unique(labels)
        if len(seen) == 1:
            model = None
            pred = np.repeat(seen[0], len(dev_x))
        else:
            model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=500))
            model.fit(raw[selected], labels)
            pred = model.predict(dev_x)
        history.append((selected.copy(), len(seen), pred))
        if i + 1 < len(BUDGETS):
            unselected = np.ones(len(raw), dtype=bool)
            unselected[selected] = False
            size = BUDGETS[i + 1] - budget
            if continuation is not None:
                next_rows = continuation(model, np.flatnonzero(unselected), size)
            elif model is None:
                next_rows = fallback_order[unselected[fallback_order]][:size]
            else:
                remain = np.flatnonzero(unselected)
                next_rows = remain[query(model, raw[remain], None, None, "entropy", size, None)]
    return history


def run():
    data = [("digits", load_digits(return_X_y=True)), ("wine", load_wine(return_X_y=True))]
    x,y,_ = acquire_seeds()
    data.append(("uci_seeds", (x,y)))
    results = {}
    with threadpool_limits(limits=1):
        for name, (x,y) in data:
            if len(np.unique(x, axis=0)) != len(x):
                raise ValueError("duplicate predictors require grouped evaluation")
            pool, dev = train_test_split(np.arange(len(y)), test_size=.25,
                                         stratify=y, random_state=43)
            raw, labels = x[pool], y[pool]
            scaled = StandardScaler().fit_transform(raw)
            records = []
            for seed in SEEDS[:32]:
                previous = orders(raw, scaled, seed)
                starts = [s[:10] for s in previous] + [centers(scaled, 10, seed)]
                histories = [trajectory(raw, lambda indices: labels[indices], x[dev], start, previous[0])
                             for start in starts]
                for i, budget in enumerate(BUDGETS):
                    arms = []
                    for h in histories:
                        acquired, classes, pred = h[i]
                        arms.append([classes, float(balanced_accuracy_score(y[dev],pred)),
                                     hashlib.sha256(acquired.astype("<i8").tobytes()).hexdigest()])
                    records.append([seed, budget, *arms])
            # Ordered 64-character hashes make this an unambiguous fixed-width ledger.
            digest = hashlib.sha256("".join(a[2] for r in records for a in r[2:]).encode("ascii")).hexdigest()
            results[name] = {"order_ledger_sha256": digest,
                             "records": [[*r[:2], *[a[:2] for a in r[2:]]] for r in records]}
    return {"scope": "development_reused_split_not_final",
            "seed_data_sha256": SEEDS_SHA256,
            "columns": ["seed", "labels", *POLICIES],
            "arm_values": ["classes_seen", "development_balanced_accuracy"],
            "results": results}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--allow-public-data", action="store_true")
    if not parser.parse_args().allow_public_data:
        parser.error("UCI Seeds requires --allow-public-data")
    print(json.dumps(run(), separators=(",", ":")))
