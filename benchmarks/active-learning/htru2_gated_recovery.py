"""Matched, bounded sequential recovery after scarce positive answers."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from htru2_readiness_recovery import INITIAL, MIN_DISTINCT_PER_CLASS
from htru2_first_batch import ARCHIVE_SHA256, SEEDS, read_archive
from native_first_batch_fit import fit_one

POLICIES = ("fixed_target", "fixed_uncertainty", "sequential_target",
            "sequential_uncertainty", "target_then_uncertainty")
BUDGETS = (5, 10)


def acquire(raw, known, revealed, available, budget, policy, ask):
    """Only ask(index) exposes a new answer; no review input is accepted."""
    known, revealed, available = map(np.asarray, (known, revealed, available))
    if (len(known) != len(revealed) or len(np.unique(known)) != len(known)
            or len(np.unique(available)) != len(available)
            or np.intersect1d(known, available).size or not np.isin(revealed, [0, 1]).all()):
        raise ValueError("disjoint records and one binary answer per known record required")
    if policy not in POLICIES or not 1 <= budget <= len(available):
        raise ValueError("invalid policy or budget")
    prior = known.tolist()
    observed = revealed.tolist()
    remaining = available.copy()
    selected, responses, target_requests = [], [], 0
    fits = fallbacks = 0
    is_fixed = policy.startswith("fixed_")
    while len(selected) < budget:
        target = policy.endswith("_target") or (
            policy == "target_then_uncertainty" and sum(observed) < MIN_DISTINCT_PER_CLASS)
        count = budget if is_fixed else 1
        if len(set(observed)) < 2:
            order = np.arange(count)
            fallbacks += 1
        else:
            model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=500))
            model.fit(raw[prior], observed)
            fits += 1
            p = model.predict_proba(raw[remaining])[:, list(model.classes_).index(1)]
            order = np.argsort(-p if target else np.abs(p - .5), kind="stable")[:count]
        batch = remaining[order]
        for i in batch:
            answer = ask(int(i))
            if answer not in (0, 1):
                raise ValueError("expected a recorded binary answer")
            selected.append(int(i))
            responses.append(int(answer))
            prior.append(int(i))
            observed.append(int(answer))
        target_requests += count if target else 0
        remaining = np.delete(remaining, order)
    return selected, responses, target_requests, fits, fallbacks


def run(archive):
    x, y = read_archive(archive)
    counts, ready, records = [], [], []
    digest = hashlib.sha256()
    with threadpool_limits(limits=1):
        for fold, (pool, dev) in enumerate(StratifiedKFold(
                n_splits=5, shuffle=True, random_state=43).split(x, y)):
            raw, answers = x[pool], y[pool]
            counts.append(np.bincount(y[dev], minlength=2).tolist())
            for seed in SEEDS:
                order = np.random.default_rng(seed).permutation(len(pool))
                old, available = order[:INITIAL], order[INITIAL:]
                observed = answers[old]
                positives = int(observed.sum())
                if positives >= MIN_DISTINCT_PER_CLASS:
                    ready.append([fold, seed, positives])
                    continue
                if INITIAL - positives < MIN_DISTINCT_PER_CLASS:
                    raise ValueError("scenario expects a positive-only shortage")
                for budget in BUDGETS:
                    arms = []
                    for policy in POLICIES:
                        calls = []
                        def ask(i):
                            if i in calls or i in old:
                                raise AssertionError("duplicate request")
                            calls.append(i)
                            return answers[i]
                        chosen, responses, target, fits, fallbacks = acquire(
                            raw, old, observed, available, budget, policy, ask)
                        assert calls == chosen and len(set(chosen)) == budget
                        digest.update(np.asarray(pool[chosen], dtype="<i8").tobytes())
                        # Analytic downstream fit even below product readiness.
                        pred = fit_one(raw, answers, np.r_[old, chosen], x[dev])
                        tn = int(((y[dev] == 0) & (pred == 0)).sum())
                        tp = int(((y[dev] == 1) & (pred == 1)).sum())
                        arms.append([sum(responses), int(positives + sum(responses)
                                     >= MIN_DISTINCT_PER_CLASS), tn, tp, target, fits, fallbacks])
                    records.append([fold, seed, positives, budget, *arms])
    return {"scope": "reused_same_table_conditional_development_not_product_training",
            "archive_sha256": ARCHIVE_SHA256, "initial_labels": INITIAL,
            "minimum_per_class": MIN_DISTINCT_PER_CLASS, "target_answer": 1,
            "columns": ["fold", "seed", "initial_positive", "extra_labels", *POLICIES],
            "arm_values": ["new_positive", "clears_minimum", "true_negatives", "true_positives",
                           "target_requests", "ranking_fits", "fallback_batches"],
            "review_counts": counts, "already_ready": ready, "records": records,
            "ordered_additional_selection_sha256": digest.hexdigest()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()
    print(json.dumps(run(args.archive), separators=(",", ":")))
