"""Development-only fixed versus variable-width whole-mixture intervals."""
import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.ensemble import ExtraTreesRegressor
from threadpoolctl import threadpool_limits

from concrete_interval_dev import LEVELS, SEEDS, group_maxima, partitions, upper_order_statistic
from concrete_regression_dev import SHA256, read_source


def center_and_scale(model, x, floor):
    """Reuse individual tree outputs for center and spread; no target inputs."""
    if not np.isfinite(floor) or floor <= 0:
        raise ValueError("scale floor must be finite and positive")
    predictions = np.stack([tree.predict(x) for tree in model.estimators_])
    # Forest predicts the ordered accumulated sum / n. Do not change that.
    total = np.zeros(predictions.shape[1])
    for values in predictions:
        total += values
    center = total/len(predictions)
    scale = np.maximum(np.std(predictions, axis=0), floor)
    if not (np.isfinite(center).all() and np.isfinite(scale).all()):
        raise ValueError("nonfinite tree outputs")
    return center, scale


def calibrate(residual, scale, groups, num, den):
    if residual.shape != scale.shape or not np.isfinite(scale).all() or (scale <= 0).any():
        raise ValueError("need one finite positive scale per observation")
    return upper_order_statistic(group_maxima(residual/scale, groups), num, den)


def summarize(residual, scale, groups, q):
    """Score exact normalized residuals; report width over review rows."""
    if q is None:
        return [None, None, None, None, len(residual), len(np.unique(groups))]
    covered = residual/scale <= q
    all_covered = group_maxima((~covered).astype(float), groups) == 0
    width = 2*q*scale
    return [round(float(width.mean()), 6), round(float(width.min()), 6),
            round(float(np.median(width)), 6), round(float(width.max()), 6),
            int(covered.sum()), int(all_covered.sum())]


def run(path):
    x, y, groups = read_source(path)
    records, partition_counts = [], []
    with threadpool_limits(limits=1):
        for seed in SEEDS:
            for fold, fit, cal, test in partitions(groups, seed):
                assert len(fit)+len(cal)+len(test) == len(x)
                for i,j in ((fit, cal),(fit,test),(cal,test)):
                    assert not np.intersect1d(groups[i],groups[j]).size
                model = ExtraTreesRegressor(n_estimators=32, random_state=43, n_jobs=1)
                model.fit(x[fit], y[fit])
                # Fixed rule, not calibrated/tuned on review. Strictly positive
                # even for a constant target (fall back to one unit).
                floor = .1*float(np.std(y[fit]))
                if floor == 0:
                    floor = 1.
                cc, cs = center_and_scale(model, x[cal], floor)
                np.testing.assert_array_equal(cc, model.predict(x[cal]))
                cal_abs = abs(cc-y[cal])
                q = [(num, den, calibrate(cal_abs, np.ones_like(cs), groups[cal], num, den),
                      calibrate(cal_abs, cs, groups[cal], num, den)) for num,den in LEVELS]
                # All choices completed without review answers.
                tc, ts = center_and_scale(model, x[test], floor)
                np.testing.assert_array_equal(tc, model.predict(x[test]))
                test_abs = abs(tc-y[test])
                partition_counts.append([seed,fold,len(fit),len(cal),len(test),
                                         len(np.unique(groups[cal])),len(np.unique(groups[test]))])
                for num,den,fixed,adaptive in q:
                    records.append([seed,fold,num,den,len(test),len(np.unique(groups[test])),
                                    round(floor,6),
                                    summarize(test_abs,np.ones_like(ts),groups[test],fixed),
                                    summarize(test_abs,ts,groups[test],adaptive)])
    return {"scope":"development_only_same_public_mixture_table",
            "source_sha256":SHA256, "partition_counts":partition_counts,
            "records":records,"columns":["seed","fold","numerator","denominator",
            "test_rows","test_groups","scale_floor_mpa","fixed","adaptive"],
            "arm_values":["mean_width_mpa","min_width_mpa","median_width_mpa","max_width_mpa",
                          "covered_rows","all_covered_groups"]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv",type=Path)
    print(json.dumps(run(parser.parse_args().csv), sort_keys=True,separators=(",",":"),allow_nan=False))
