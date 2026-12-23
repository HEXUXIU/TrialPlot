"""Matched first-label batches on UCI HTRU2; same-table development only."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import zipfile

import numpy as np
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from native_first_batch_centers import POLICIES, centers
from native_first_batch_fit import BUDGETS, fit_one, orders

ARCHIVE_SHA256 = "ba442c076dd22a8952700f26e38499fc1806037dcf7bea0e125e6bfba393f379"
ARCHIVE_URL = "https://archive.ics.uci.edu/static/public/372/htru2.zip"
SEEDS = tuple(range(801, 809))


def validate_table(table):
    if table.ndim != 2 or table.shape[1] != 9 or not np.isfinite(table).all():
        raise ValueError("expected eight finite measurements and a binary answer")
    x, y = table[:, :8], table[:, 8]
    if not np.array_equal(np.unique(y), [0, 1]):
        raise ValueError("both binary classes must be present")
    if len(np.unique(x, axis=0)) != len(x):
        raise ValueError("duplicate measurements require a grouped split")
    return x, y.astype(np.int64)


def read_archive(path):
    contents = Path(path).read_bytes()
    if hashlib.sha256(contents).hexdigest() != ARCHIVE_SHA256:
        raise ValueError("unexpected HTRU2 archive SHA-256")
    with zipfile.ZipFile(io.BytesIO(contents)) as z:
        # The source uses CR-only record delimiters.
        raw = z.read("HTRU_2.csv").decode("ascii")
    x, y = validate_table(np.loadtxt(io.StringIO(raw, newline=None), delimiter=","))
    if x.shape != (17898, 8) or np.bincount(y).tolist() != [16259, 1639]:
        raise ValueError("unexpected HTRU2 source counts")
    return x, y


def measure(x, y, folds=5, seeds=SEEDS, budgets=BUDGETS):
    # The split is stratified by the evaluator, not supplied to the selectors.
    records, fold_counts = [], []
    selection_hash = hashlib.sha256()
    with threadpool_limits(limits=1):
        for fold, (pool, dev) in enumerate(StratifiedKFold(
                n_splits=folds, shuffle=True, random_state=43).split(x, y)):
            assert not np.intersect1d(pool, dev).size
            raw, answers = x[pool], y[pool]
            scaled = StandardScaler().fit_transform(raw)
            counts = np.bincount(y[dev], minlength=2)
            fold_counts.append([len(pool), int(answers.sum()), *counts.tolist()])
            for seed in seeds:
                previous = orders(raw, scaled, seed)
                for budget in budgets:
                    if budget not in BUDGETS:
                        raise ValueError("budget not in the fixed design")
                    choices = [s[:budget] for s in previous] + [centers(scaled, budget, seed)]
                    arms = []
                    for chosen in choices:
                        assert len(chosen) == len(np.unique(chosen)) == budget
                        selection_hash.update(np.asarray(pool[chosen], dtype="<i8").tobytes())
                        pred = fit_one(raw, answers, chosen, x[dev])
                        tn = int(((y[dev] == 0) & (pred == 0)).sum())
                        tp = int(((y[dev] == 1) & (pred == 1)).sum())
                        arms.append([int(answers[chosen].sum()), tn, tp])
                    records.append([fold, seed, budget, *arms])
    return {"fold_counts": fold_counts, "records": records,
            "ordered_selection_sha256": selection_hash.hexdigest()}


def run(archive):
    x, y = read_archive(archive)
    return {"scope": "same_table_stratified_development_no_source_group_or_final_claim",
            "archive_url": ARCHIVE_URL, "archive_sha256": ARCHIVE_SHA256,
            "rows": len(y), "features": x.shape[1], "positives": int(y.sum()),
            "columns": ["fold", "seed", "labels", *POLICIES],
            "fold_count_columns": ["pool_size", "pool_positive", "dev_negative", "dev_positive"],
            "arm_values": ["acquired_positives", "true_negatives", "true_positives"],
            **measure(x, y)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()
    print(json.dumps(run(args.archive), separators=(",", ":")))
