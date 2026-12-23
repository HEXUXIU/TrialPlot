"""Development-only comparison of row and whole-mixture prediction intervals."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from concrete_regression_dev import SHA256, read_source

# Exact integer fractions; e.g. 9/10 means requested 90% coverage.
LEVELS = ((9, 10), (19, 20))
SEEDS = (1101, 1102, 1103, 1104)


def upper_order_statistic(scores, numerator, denominator):
    """Return kth smallest at ceil((n+1)*coverage), or None if infinite."""
    scores = np.asarray(scores, dtype=float)
    if (scores.ndim != 1 or not len(scores) or
            not np.isfinite(scores).all() or (scores < 0).any()
            or not 0 < numerator < denominator):
        raise ValueError("need nonempty finite residuals and valid coverage")
    k = ((len(scores)+1)*numerator+denominator-1)//denominator
    if k > len(scores):
        return None
    return float(np.partition(scores, k-1)[k-1])


def group_maxima(scores, groups):
    scores = np.asarray(scores, dtype=float)
    groups = np.asarray(groups)
    if (scores.ndim != 1 or scores.shape != groups.shape or not len(scores)
            or not np.isfinite(scores).all() or (scores < 0).any()):
        raise ValueError("need one finite nonnegative residual per record")
    _, inverse = np.unique(groups, return_inverse=True)
    maxima = np.zeros(int(inverse.max())+1)
    np.maximum.at(maxima, inverse, scores)
    return maxima


def partitions(groups, seed):
    """Randomize groups before allocating outer folds and calibration groups."""
    rng = np.random.default_rng(seed)
    shuffled = rng.permutation(np.unique(groups))
    for fold, test_groups in enumerate(np.array_split(shuffled, 5)):
        remaining = rng.permutation(shuffled[~np.isin(shuffled, test_groups)])
        # 1/4 of the remaining groups for calibration, rest for fitting.
        n_cal = len(remaining)//4
        cal_groups, fit_groups = remaining[:n_cal], remaining[n_cal:]
        fit, cal, test = [np.flatnonzero(np.isin(groups, g)) for g in
                          (fit_groups, cal_groups, test_groups)]
        yield fold, fit, cal, test


def counts(residual, group_residual, q):
    if q is None:
        # A vacuous infinite interval is not a usable finite prediction.
        return [None, len(residual), len(group_residual)]
    return [round(q, 6), int((residual <= q).sum()),
            int((group_residual <= q).sum())]


def run(path):
    x, y, groups = read_source(path)
    records, splits, digest = [], [], hashlib.sha256()
    with threadpool_limits(limits=1):
        for seed in SEEDS:
            for fold, fit, cal, test in partitions(groups, seed):
                assert len(fit)+len(cal)+len(test) == len(x)
                for i, j in ((fit, cal), (fit, test), (cal, test)):
                    assert not np.intersect1d(i, j).size
                    assert not np.intersect1d(groups[i], groups[j]).size
                sizes = [len(v) for v in (fit, cal, test)]
                group_sizes = [len(np.unique(groups[v])) for v in (fit, cal, test)]
                for part in (fit, cal, test):
                    digest.update(np.asarray([len(part)], dtype="<i8").tobytes())
                    digest.update(np.asarray(part, dtype="<i8").tobytes())
                splits.append([seed, fold, *sizes, *group_sizes])
                for name, model in (
                    ("ridge", make_pipeline(StandardScaler(), Ridge(alpha=1))),
                    ("extra_trees", ExtraTreesRegressor(n_estimators=32, random_state=43, n_jobs=1)),
                ):
                    model.fit(x[fit], y[fit])
                    cal_abs = abs(model.predict(x[cal])-y[cal])
                    cal_max = group_maxima(cal_abs, groups[cal])
                    # Both widths are fixed without seeing any held-out outcomes.
                    widths = [(num, den, upper_order_statistic(cal_abs, num, den),
                               upper_order_statistic(cal_max, num, den))
                              for num, den in LEVELS]
                    test_abs = abs(model.predict(x[test])-y[test])
                    test_max = group_maxima(test_abs, groups[test])
                    for num, den, row_q, group_q in widths:
                        records.append([seed, fold, name, num, den, len(test_abs), len(test_max),
                                        counts(test_abs, test_max, row_q),
                                        counts(test_abs, test_max, group_q)])
    return {"scope": "development_only_mixture_proxy_not_new_lab_not_sota",
            "source_sha256": SHA256, "split_sha256": digest.hexdigest(),
            "split_columns": ["seed", "fold", "fit_rows", "cal_rows", "test_rows",
                              "fit_groups", "cal_groups", "test_groups"],
            "splits": splits, "records": records,
            "columns": ["seed", "fold", "model", "coverage_numerator", "coverage_denominator",
                        "test_rows", "test_groups", "row_calibration", "group_max_calibration"],
            "arm_values": ["halfwidth_mpa_or_null_if_infinite", "rows_covered", "groups_all_covered"]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path)
    print(json.dumps(run(parser.parse_args().csv), sort_keys=True, separators=(",", ":"), allow_nan=False))
