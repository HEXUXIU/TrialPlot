"""Optional binary decision policy; never used for fitting or acquisition."""

import numpy as np


def positive_scores(model, X, class_index):
    scores = model.predict_proba(X)[:, class_index]
    if not np.isfinite(scores).all() or not np.logical_and(scores >= 0, scores <= 1).all():
        raise ValueError("binary decision requires finite model scores between 0 and 1")
    return scores


def fit_decision(scores, positive, class_index, false_negative_cost):
    """Scan score plateaus; equal costs prefer fewer positive predictions."""
    order = np.argsort(-scores, kind="stable")
    scores, positive = scores[order], positive[order]
    starts = np.r_[0, np.flatnonzero(scores[1:] != scores[:-1]) + 1]
    widths = np.diff(np.r_[starts, len(scores)])
    true_positives = np.add.reduceat(positive, starts)
    # Compare costs exactly for the input float ratio, without overflow or epsilon ties.
    numerator, denominator = false_negative_cost.as_integer_ratio()
    fn = int(positive.sum())
    fp, threshold, best = 0, None, fn * numerator
    for score, width, tp in zip(scores[starts], widths, true_positives):
        fn -= int(tp)
        fp += int(width - tp)
        cost = fn * numerator + fp * denominator
        if cost < best:
            threshold, best = float(score), cost
    return {"positive_class_index": class_index, "threshold": threshold,
            "false_negative_cost_relative_to_false_positive": false_negative_cost}


def predict_bundle(bundle, X):
    model = bundle["model"]
    rule = bundle.get("binary_decision")
    if rule is None:
        return model.predict(X)
    ix = rule["positive_class_index"]
    threshold = rule["threshold"]
    if threshold is None:
        return np.full(len(X), model.classes_[1 - ix], dtype=model.classes_.dtype)
    return np.where(positive_scores(model, X, ix) >= threshold, model.classes_[ix], model.classes_[1 - ix])


def decision_counts(actual_positive, predicted_positive):
    return {
        "false_negatives": int(np.count_nonzero(actual_positive & ~predicted_positive)),
        "false_positives": int(np.count_nonzero(~actual_positive & predicted_positive)),
        "actual_positives": int(np.count_nonzero(actual_positive)),
        "actual_negatives": int(np.count_nonzero(~actual_positive)),
    }
