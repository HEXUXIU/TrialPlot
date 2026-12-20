"""Development-only, local OpenML task 3 pilot with one untouched outer fold."""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
import tempfile
import time

import joblib
import numpy as np
import sklearn
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder
from threadpoolctl import threadpool_limits

DATA_SHA = "b22a8a12bd40648400b000bad0545683b8ecd33ac84f2c265dd5c309c832fd69"
SPLIT_SHA = "a0886aee707c3c319627ab4a66be5bf88bb126c4a606dd19a8f67eb96636cd47"
ROWS = 3196
FOLD = 0
SEED = 43


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_committed_models(directory, digests):
    """Verify all requested artifacts before loading exactly their checked bytes."""
    blobs = {}
    for name, expected in digests.items():
        blob = (directory / (name + ".joblib")).read_bytes()
        if hashlib.sha256(blob).hexdigest() != expected:
            raise RuntimeError("committed artifact changed: " + name)
        blobs[name] = blob
    # These are artifacts just made by this trusted runner, never user files.
    return {name: joblib.load(io.BytesIO(blob)) for name, blob in blobs.items()}


def arff_rows(path, selected=None):
    """Dense ARFF only for these pinned task files; skip unselected rows before parsing."""
    rowid = 0
    in_data = False
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            line = line.strip()
            if not line or line.startswith("%"):
                continue
            if in_data:
                if selected is None or rowid in selected:
                    yield rowid, next(csv.reader([line.replace("'", "")], skipinitialspace=True))
                rowid += 1
            elif line.lower() == "@data":
                in_data = True
    if not in_data:
        raise ValueError("missing ARFF data section")


def load_fold(split, *, expected_rows=ROWS, fold_id=FOLD):
    train, test = set(), set()
    for _, (partition, rowid, repeat, fold) in arff_rows(split):
        if (int(repeat), int(fold)) != (0, fold_id):
            continue
        target = {"TRAIN": train, "TEST": test}[partition]
        rowid = int(rowid)
        if rowid in target:
            raise ValueError("duplicate row in official partition")
        target.add(rowid)
    if train & test or train | test != set(range(expected_rows)) or not train or not test:
        raise ValueError("invalid official train/test partition")
    return train, test


def read_partition(data, ids, *, expected_columns=37):
    rows = list(arff_rows(data, ids))
    if {i for i, _ in rows} != ids:
        raise ValueError("dataset does not cover all requested row IDs")
    matrix = np.asarray([row for _, row in rows])
    if matrix.shape != (len(ids), expected_columns):
        raise ValueError("unexpected predictor/target count")
    return matrix[:, :-1], matrix[:, -1]


def run(data, split):
    started = time.monotonic()
    if sha(data) != DATA_SHA or sha(split) != SPLIT_SHA:
        raise ValueError("input failed task 3 SHA-256 check")
    train, test = load_fold(split)
    X, y = read_partition(data, train)
    a, b = train_test_split(np.arange(len(y)), test_size=.2, stratify=y, random_state=SEED)
    models = {"logistic": LogisticRegression(max_iter=600, random_state=SEED),
              "extra_trees": ExtraTreesClassifier(n_estimators=80, n_jobs=1, random_state=SEED)}
    results = {}
    with tempfile.TemporaryDirectory() as tmp, threadpool_limits(limits=1):
        for name, model in models.items():
            tick = time.monotonic()
            pipe = make_pipeline(OneHotEncoder(handle_unknown="ignore"), model)
            pipe.fit(X[a], y[a])
            path = Path(tmp) / (name + ".joblib")
            joblib.dump(pipe, path)
            results[name] = {"validation_balanced_accuracy": balanced_accuracy_score(y[b], pipe.predict(X[b])),
                             "fit_validation_export_seconds": time.monotonic() - tick,
                             "committed_model_sha256": sha(path)}
        winner = max(results, key=lambda name: results[name]["validation_balanced_accuracy"])
        # No selection or refit after parsing the held-out partition.
        committed = load_committed_models(
            Path(tmp), {name: r["committed_model_sha256"] for name, r in results.items()})
        XT, yT = read_partition(data, test)
        for name, final in committed.items():
            results[name]["test_balanced_accuracy"] = balanced_accuracy_score(yT, final.predict(XT))
    return dict(task_id=3, repeat=0, fold=FOLD, inner_seed=SEED, fit_rows=len(a), validation_rows=len(b),
                test_rows=len(test), winner=winner, results=results, seconds_wall=time.monotonic() - started,
                sklearn=sklearn.__version__, numpy=np.__version__, joblib=joblib.__version__)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("splits", type=Path)
    args = parser.parse_args()
    try:
        print(json.dumps(run(args.data, args.splits), indent=2))
    except (OSError, ValueError) as exc:
        parser.exit(1, f"task 3 pilot: {exc}\n")
