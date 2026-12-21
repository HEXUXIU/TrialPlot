"""Development-only bounded FLAML pilot on the pinned OpenML task 3 fold."""
import argparse
from importlib.metadata import version
import json
from pathlib import Path
import tempfile
import time

import joblib
import numpy as np
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder
from threadpoolctl import threadpool_limits

from openml_task3_pilot import DATA_SHA, SPLIT_SHA, FOLD, SEED, load_committed_models, load_fold, read_partition, sha

ESTIMATORS = ("lgbm", "xgboost", "rf", "extra_tree")
TRIALS = 20


def loss(X_val, y_val, estimator, *args):
    score = balanced_accuracy_score(y_val, estimator.predict(X_val))
    return 1.0 - score, {"balanced_accuracy": score}


def run(data, splits):
    from flaml import AutoML

    if sha(data) != DATA_SHA or sha(splits) != SPLIT_SHA:
        raise ValueError("input failed task 3 SHA-256 check")
    train_ids, test_ids = load_fold(splits)
    X, text_y = read_partition(data, train_ids)
    classes, y = np.unique(text_y, return_inverse=True)
    fit, val = train_test_split(np.arange(len(y)), test_size=.2, stratify=y, random_state=SEED)
    with tempfile.TemporaryDirectory() as td, threadpool_limits(limits=1):
        root = Path(td)
        encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
        fit_x, val_x = encoder.fit_transform(X[fit]), encoder.transform(X[val])
        automl = AutoML()
        start = time.monotonic()
        cpu_start = time.process_time()
        automl.fit(
            X_train=fit_x, y_train=y[fit], X_val=val_x, y_val=y[val],
            task="classification", eval_method="holdout", metric=loss,
            estimator_list=list(ESTIMATORS), max_iter=TRIALS, time_budget=-1,
            sample=False, retrain_full=False, ensemble=False, n_jobs=1,
            seed=SEED, verbose=0, log_file_name=str(root / "trials.jsonl"), log_type="all",
        )
        wall, cpu = time.monotonic() - start, time.process_time() - cpu_start
        log = [json.loads(line) for line in (root / "trials.jsonl").read_text().splitlines()]
        log = [r for r in log if "record_id" in r]
        if len(log) != TRIALS or any(r["sample_size"] != len(fit) for r in log):
            raise ValueError("unexpected trial count or sampled fit set")
        pipe = make_pipeline(encoder, automl.model.estimator)
        path = root / "flaml.joblib"
        joblib.dump(pipe, path)
        hashes = {"flaml": sha(path)}
        fixed = load_committed_models(root, hashes)["flaml"]
        v = balanced_accuracy_score(y[val], fixed.predict(X[val]))
        if not np.isclose(v, 1 - automl.best_loss, atol=1e-12, rtol=0):
            raise ValueError("reloaded artifact disagrees with selected validation score")
        XT, yt = read_partition(data, test_ids)
        test_pred = classes[fixed.predict(XT).astype(int)]
        return {
            "role": "development-only",
            "task_id": 3, "repeat": 0, "fold": FOLD, "inner_seed": SEED,
            "fit_rows": len(fit), "validation_rows": len(val), "test_rows": len(yt),
            "trial_cap": TRIALS, "configured_threads": 1, "eligible_estimators": ESTIMATORS,
            "selected": automl.best_estimator, "selected_config": automl.best_config,
            "validation_balanced_accuracy": v,
            "test_balanced_accuracy": balanced_accuracy_score(yt, test_pred),
            "model_sha256": hashes["flaml"], "search_wall_seconds": wall, "search_cpu_seconds": cpu,
            "trials": [{k: r[k] for k in ("learner", "validation_loss", "sample_size", "config")} for r in log],
            "versions": {pkg: version(pkg) for pkg in (
                "FLAML", "xgboost-cpu", "lightgbm", "scipy", "numpy", "scikit-learn", "joblib", "pandas")},
        }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("splits", type=Path)
    args = parser.parse_args()
    print(json.dumps(run(args.data, args.splits), indent=2, allow_nan=False))
