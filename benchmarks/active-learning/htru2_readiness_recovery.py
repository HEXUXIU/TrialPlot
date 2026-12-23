"""Explore a bounded next batch after too few observed positives on HTRU2."""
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

from agentic_automl.core import MIN_DISTINCT_PER_CLASS
from htru2_first_batch import ARCHIVE_SHA256, SEEDS, read_archive
from native_first_batch_centers import centers
from native_first_batch_fit import fit_one

INITIAL = 60
ADDITIONAL = (2, 5, 10)
POLICIES = ("uniform", "remaining_centers", "uncertainty", "target_score", "target_score_diverse")


def select_batches(raw, known, revealed, available, budget, seed):
    """The selector receives only answers of already-known records.

    The requested target is explicitly 1. If there is no observed positive
    to learn from (or no negative), score-based arms fall back to uniform.
    The returned arrays contain only previously unanswered record indices.
    """
    known, revealed, available = map(np.asarray, (known, revealed, available))
    if (len(known) != len(revealed) or len(np.unique(known)) != len(known)
            or len(np.unique(available)) != len(available) or np.intersect1d(known, available).size):
        raise ValueError("known and available must be disjoint, with one answer per known record")
    if not 1 <= budget <= len(available):
        raise ValueError("requested budget must fit remaining measurements")
    uniform = available[:budget]
    scaled = StandardScaler().fit_transform(raw[available])
    representative = available[centers(scaled, budget, seed)]
    if len(np.unique(revealed)) != 2:
        return (uniform, representative, uniform, uniform, uniform), True

    # This provisional ranking model is a research operation, not a trained
    # product bundle, and never sees unrequested or review answers.
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=500))
    model.fit(raw[known], revealed)
    p = model.predict_proba(raw[available])[:, list(model.classes_).index(1)]
    uncertain = np.argsort(np.abs(p - .5), kind="stable")[:budget]
    ranked = np.argsort(-p, kind="stable")
    top = ranked[:min(4 * budget, len(ranked))]
    diverse = available[top[centers(scaled[top], budget, seed)]]
    return (uniform, representative, available[uncertain],
            available[ranked[:budget]], diverse), False


def measure(x, y, folds=5, seeds=SEEDS, budgets=ADDITIONAL):
    counts, ready_initial, records = [], [], []
    selection_hash = hashlib.sha256()
    with threadpool_limits(limits=1):
        for fold, (pool, dev) in enumerate(StratifiedKFold(
                n_splits=folds, shuffle=True, random_state=43).split(x, y)):
            raw, answers = x[pool], y[pool]
            counts.append(np.bincount(y[dev], minlength=2).tolist())
            for seed in seeds:
                order = np.random.default_rng(seed).permutation(len(pool))
                prior = order[:INITIAL]
                available = order[INITIAL:]
                revealed = answers[prior]
                positives = int(revealed.sum())
                need = MIN_DISTINCT_PER_CLASS - positives
                if need <= 0:
                    ready_initial.append([fold, seed, positives])
                    continue
                if INITIAL - positives < MIN_DISTINCT_PER_CLASS:
                    raise ValueError("the fixed research scenario expects a shortage only in the positive class")
                for budget in budgets:
                    choices, fallback = select_batches(raw, prior, revealed, available, budget, seed)
                    arms = []
                    for chosen in choices:
                        assert len(chosen) == len(set(chosen)) == budget
                        assert not np.intersect1d(prior, chosen).size
                        selection_hash.update(np.asarray(pool[chosen], dtype="<i8").tobytes())
                        revealed_new = int(answers[chosen].sum())
                        # An analytic common classifier may be fitted even if
                        # readiness failed. This is not a delivered product model.
                        pred = fit_one(raw, answers, np.r_[prior, chosen], x[dev])
                        tn = int(((y[dev] == 0) & (pred == 0)).sum())
                        tp = int(((y[dev] == 1) & (pred == 1)).sum())
                        arms.append([revealed_new, int(revealed_new >= need), tn, tp])
                    records.append([fold, seed, positives, budget, fallback, *arms])
    return {"review_counts": counts, "already_ready": ready_initial,
            "records": records, "ordered_additional_selection_sha256": selection_hash.hexdigest()}


def run(archive):
    x, y = read_archive(archive)
    return {"scope": "conditional_shortage_reused_same_table_development_not_product_training",
            "archive_sha256": ARCHIVE_SHA256, "initial_labels": INITIAL,
            "minimum_per_class": MIN_DISTINCT_PER_CLASS, "target_answer": 1,
            "columns": ["fold", "seed", "initial_positive", "extra_labels", "ranking_fallback", *POLICIES],
            "arm_values": ["new_positive", "clears_minimum", "true_negatives", "true_positives"],
            **measure(x, y)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()
    print(json.dumps(run(args.archive), separators=(",", ":")))
