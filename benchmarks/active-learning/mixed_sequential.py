"""Fixed coverage/entropy allocations after a common label-blind start."""
import argparse
import hashlib
import json

import numpy as np
from sklearn.datasets import load_digits, load_wine
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from agentic_automl.core import query
from agentic_automl.sources import acquire_seeds, SEEDS_SHA256
from native_first_batch_centers import centers
from native_first_batch_fit import fit_one
from sequential_first_batch import trajectory, BUDGETS, SEEDS

POLICIES = ("entropy", "coverage", "half_coverage", "one_shot_centers")


def next_batch(raw, scaled, order, seed, policy):
    """Choose a complete undisclosed batch before requesting any answer."""
    def plan(model, remain, size):
        ncover = size if policy == "coverage" else size // 2
        picked = remain[centers(scaled[remain], ncover, seed + size)]
        rest = remain[~np.isin(remain, picked)]
        extra = size - ncover
        if not extra:
            return picked
        if model is None:
            other = order[np.isin(order, rest)][:extra]
        else:
            other = rest[query(model, raw[rest], None, None, "entropy", extra, None)]
        return np.r_[picked, other]
    if policy not in ("coverage", "half_coverage"):
        raise ValueError("unknown continuation")
    return plan


def run():
    data = [("digits", load_digits(return_X_y=True)), ("wine", load_wine(return_X_y=True))]
    x,y,_ = acquire_seeds()
    data.append(("uci_seeds", (x,y)))
    results = {}
    with threadpool_limits(limits=1):
        for name,(x,y) in data:
            if len(np.unique(x, axis=0)) != len(x):
                raise ValueError("duplicate predictors require grouped evaluation")
            pool,dev = train_test_split(np.arange(len(y)), test_size=.25,
                                        stratify=y, random_state=43)
            raw, labels = x[pool], y[pool]
            scaled = StandardScaler().fit_transform(raw)
            records, digest = [], hashlib.sha256()
            for seed in SEEDS[:32]:
                order = np.random.default_rng(seed).permutation(len(raw))
                initial = centers(scaled, 10, seed)
                histories = [trajectory(raw, lambda i: labels[i], x[dev], initial, order)]
                for policy in POLICIES[1:3]:
                    histories.append(trajectory(raw, lambda i: labels[i], x[dev], initial, order,
                                                next_batch(raw,scaled,order,seed,policy)))
                # Same budget comparison, not a sequential arm.
                one_shot = []
                for budget in BUDGETS:
                    picks = centers(scaled, budget, seed)
                    one_shot.append((picks, len(np.unique(labels[picks])),
                                     fit_one(raw,labels,picks,x[dev])))
                for i,budget in enumerate(BUDGETS):
                    arms=[]
                    for h in [*histories, one_shot]:
                        picked, count, pred = h[i]
                        assert len(picked)==len(set(picked))==budget
                        digest.update(picked.astype("<i8").tobytes())
                        arms.append([count,float(balanced_accuracy_score(y[dev],pred))])
                    records.append([seed,budget,*arms])
            results[name] = {"order_ledger_sha256":digest.hexdigest(),"records":records}
    return {"scope":"development_reused_split_not_final",
            "seed_data_sha256":SEEDS_SHA256,"columns":["seed","labels",*POLICIES],
            "arm_values":["classes_seen","development_balanced_accuracy"],"results":results}


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--allow-public-data",action="store_true")
    if not p.parse_args().allow_public_data:
        p.error("UCI Seeds requires --allow-public-data")
    print(json.dumps(run(),separators=(",",":")))
