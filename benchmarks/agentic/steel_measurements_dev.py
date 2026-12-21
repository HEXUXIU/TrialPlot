"""Fixed controls on inner splits of the pinned, clean Steel training CSV."""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path

import numpy as np
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

PIN = "095325a4b10d5a4dcf102ff01ea09809af19c832be13e232dd9dd0e5c989c44a"


def read_projection(raw):
    if hashlib.sha256(raw).hexdigest() != PIN:
        raise ValueError("use the pinned measurements-only official fold-0 training CSV")
    rows = csv.reader(io.StringIO(raw.decode("ascii")), strict=True)
    if next(rows) != [f"V{i}" for i in range(1, 28)] + ["target"]:
        raise ValueError("unexpected measurement/target columns")
    table = np.array([list(map(float, row)) for row in rows])
    if table.shape != (1746, 28) or not np.isfinite(table).all():
        raise ValueError("invalid measurement projection")
    return table[:, :-1], table[:, -1].astype(int)


def partitions(y, seed):
    pool, val = train_test_split(np.arange(len(y)), test_size=0.2,
                                 stratify=y, random_state=seed)
    ordered = np.random.default_rng(seed).permutation(pool)
    return ordered, val


def run(raw):
    x, y = read_projection(raw)
    results = []
    with threadpool_limits(limits=1):
        for seed in (43, 44, 45):
            order, val = partitions(y, seed)
            for n in (60, 240, len(order)):
                fit = order[:n]
                if len(set(y[fit])) != 2 or len(set(y[val])) != 2:
                    raise ValueError("both roles need both classes")
                controls = {
                    "logistic": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
                    "extra_trees": ExtraTreesClassifier(n_estimators=80, random_state=seed, n_jobs=1),
                }
                for name, model in controls.items():
                    pred = model.fit(x[fit], y[fit]).predict(x[val])
                    results.append(dict(seed=seed, labels=n, model=name, validation_rows=len(val),
                                        balanced_accuracy=float(balanced_accuracy_score(y[val], pred))))
    return results


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("train_only_csv", type=Path)
    args = p.parse_args()
    try:
        print(json.dumps(run(args.train_only_csv.read_bytes()), sort_keys=True, indent=2))
    except (OSError, ValueError) as exc:
        p.exit(2, f"Steel development control: {exc}\n")
