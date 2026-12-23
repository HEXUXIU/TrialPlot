"""Optional binary decision policy; never used for fitting or acquisition."""

import numpy as np


def positive_scores(model, X, class_index):
    scores = model.predict_proba(X)[:, class_index]
    if not np.isfinite(scores).all() or not np.logical_and(scores >= 0, scores <= 1).all():
        raise ValueError("binary decision requires finite model scores between 0 and 1")
    return scores


def fit_decision(scores, positive, class_index, false_negative_cost, *,
                 validation_max_misses=None, validation_max_false_alarms=None,
                 validation_max_flagged=None):
    """Scan validation score plateaus; ties prefer fewer positive predictions.

    Optional limits apply only to these labeled examples. If no cutoff is
    feasible, raise instead of quietly relaxing an agreed limit. The total
    flagged cap includes both true and false positives. Never split a tie.
    """
    caps = (validation_max_misses, validation_max_false_alarms, validation_max_flagged)
    if any(cap is not None and (type(cap) is not int or cap < 0) for cap in caps):
        raise ValueError("validation error limits must be nonnegative integers")

    order = np.argsort(-scores, kind="stable")
    scores, positive = scores[order], positive[order]
    starts = np.r_[0, np.flatnonzero(scores[1:] != scores[:-1]) + 1]
    widths = np.diff(np.r_[starts, len(scores)])
    true_positives = np.add.reduceat(positive, starts)
    # Compare costs exactly for the input float ratio, without overflow or epsilon ties.
    numerator, denominator = false_negative_cost.as_integer_ratio()
    positives = fn = int(positive.sum())
    negatives = len(positive) - positives
    fp, flagged, threshold = 0, 0, None
    miss_ok = validation_max_misses is None or fn <= validation_max_misses
    best = fn * numerator if miss_ok else None
    fewest_misses_within_recheck_limit = fn
    fewest_rechecks_within_miss_limit = 0 if miss_ok else None
    for score, width, tp in zip(scores[starts], widths, true_positives):
        fn -= int(tp)
        fp += int(width - tp)
        flagged += int(width)
        miss_ok = validation_max_misses is None or fn <= validation_max_misses
        recheck_ok = validation_max_false_alarms is None or fp <= validation_max_false_alarms
        # Along this scan, misses never increase and false alarms never decrease.
        if recheck_ok:
            fewest_misses_within_recheck_limit = fn
        if miss_ok and fewest_rechecks_within_miss_limit is None:
            fewest_rechecks_within_miss_limit = fp
        cost = fn * numerator + fp * denominator
        total_ok = validation_max_flagged is None or flagged <= validation_max_flagged
        if miss_ok and recheck_ok and total_ok and (best is None or cost < best):
            threshold, best = float(score), cost
    if best is None:
        if validation_max_flagged is not None:
            raise ValueError(
                "no cutoff meets all requested validation limits, including "
                f"at most {validation_max_flagged} total flagged. "
                "Equal scores stay together. Limits unchanged; no final score or model bundle."
            )
        raise ValueError(
            "no cutoff meets the error limits on these validation examples. "
            f"Keeping false alarms at {validation_max_false_alarms} or fewer: "
            f"fewest misses {fewest_misses_within_recheck_limit}/{positives}. "
            f"Keeping misses at {validation_max_misses} or fewer: "
            f"fewest false alarms {fewest_rechecks_within_miss_limit}/{negatives}. "
            "Limits unchanged; no final score or model bundle."
        )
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
        "predicted_positives": int(np.count_nonzero(predicted_positive)),
    }
