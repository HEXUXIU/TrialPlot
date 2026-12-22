"""Development probe: can a separate validation batch choose a first-batch policy?"""
import json

import numpy as np
from sklearn.datasets import load_digits, load_wine
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from native_first_batch_fit import BUDGETS, POLICIES, SEEDS, fit_one, orders


def choose(values):
    """Take the first maximum, so a tie with uniform leaves uniform in place."""
    return max(range(len(values)), key=values.__getitem__)


def run():
    results = {}
    with threadpool_limits(limits=1):
        for name, loader in (("digits", load_digits), ("wine", load_wine)):
            x, y = loader(return_X_y=True)
            pool, dev = train_test_split(np.arange(len(y)), test_size=.25,
                                          stratify=y, random_state=43)
            validation, review = train_test_split(dev, test_size=.5, stratify=y[dev],
                                                   random_state=44)
            assert np.unique(np.concatenate((pool, validation, review))).size == len(y)
            raw, labels = x[pool], y[pool]
            scaled = StandardScaler().fit_transform(raw)
            # One learner fit per candidate; neither held-back half affects the fit.
            eval_x = x[np.r_[validation, review]]
            records = []
            for seed in SEEDS[:32]:
                selections = orders(raw, scaled, seed)
                for b in BUDGETS:
                    acquisitions = [indices[:b] for indices in selections]
                    preds = [fit_one(raw, labels, indices, eval_x) for indices in acquisitions]
                    coverage = [len(np.unique(labels[indices])) for indices in acquisitions]
                    scores = [float(balanced_accuracy_score(y[validation], p[:len(validation)]))
                              for p in preds]
                    picks = [choose(coverage), choose(scores)]
                    reviewed = [float(balanced_accuracy_score(y[review], p[len(validation):]))
                                for p in preds]
                    union = int(len(np.unique(np.concatenate(acquisitions))))
                    # A single uniform fit can spend all the same unique training labels.
                    uniform_at_union = fit_one(raw, labels, selections[0][:union], eval_x)
                    budget_control = float(balanced_accuracy_score(y[review], uniform_at_union[len(validation):]))
                    records.append([seed, b, coverage, scores, picks, reviewed, union, budget_control])
            results[name] = {"training_pool": len(pool), "choice_examples": len(validation),
                             "review_examples": len(review), "records": records}
    return {"scope": "subsplit_of_reused_development_split_not_confirmation",
            "arms_in_tie_break_order": POLICIES,
            "columns": ["seed", "budget_per_arm", "coverage_by_arm", "validation_by_arm",
                        "chosen_arm_by_coverage_then_validation", "review_by_arm",
                        "unique_training_labels_if_all_arms_purchased", "uniform_review_at_union_cost"],
            "datasets": results}


if __name__ == "__main__":
    print(json.dumps(run(), separators=(",", ":")))
