"""Audit Shuttle lineage and overlap without fitting or scoring a model."""
import argparse
from collections import Counter
import io
import json
from pathlib import Path
import subprocess
from zipfile import ZipFile

from audit_openml_car import arff_body, pinned

DATA = "d0e47eb009fe0b77e67ec16a21d64efb69073dfb5f405936b7a51fc1dc22c9fd"
SPLITS = "74c56a00e0193e2cca88d1f6c12dd1b018a2e3e1072c825c4fc8bb3216b0807a"
UCI = "a03e1f23755093eff5b8d9656f944ae3240a376065cf4360d090f5fe0aff9bef"


def summarize_folds(rows, full, no_time):
    size = len(full)
    train, test = [set() for _ in range(10)], [set() for _ in range(10)]
    for role, row, repeat, fold in rows:
        i, k = int(row), int(fold)
        if repeat != "0" or not 0 <= k < 10 or not 0 <= i < size or role not in {"TRAIN", "TEST"}:
            raise ValueError("invalid split assignment")
        part = (train if role == "TRAIN" else test)[k]
        if i in part:
            raise ValueError("duplicated split entry")
        part.add(i)
    covered = set()
    results = []
    for k, (a, b) in enumerate(zip(train, test, strict=True)):
        if not a or not b or a & b or len(a | b) != size or covered & b:
            raise ValueError("inconsistent fold assignments")
        covered.update(b)
        times = {full[i][0] for i in a}
        left = {full[i] for i in a}
        no_time_left = {no_time[i] for i in a}
        results.append(dict(fold=k, train=len(a), test=len(b),
                            test_same_time_value_in_train=sum(full[i][0] in times for i in b),
                            test_same_predictors_in_train=sum(full[i] in left for i in b),
                            test_same_predictors_without_time_in_train=sum(no_time[i] in no_time_left for i in b)))
    if len(covered) != size:
        raise ValueError("not every row has one test assignment")
    return results


def count_original_overlap(train, test):
    times = {r[0] for r in train}
    all_features = {r[:-1] for r in train}
    no_time = {r[1:-1] for r in train}
    return dict(test_same_time_value_in_train=sum(r[0] in times for r in test),
                test_same_predictors_in_train=sum(r[:-1] in all_features for r in test),
                test_same_predictors_without_time_in_train=sum(r[1:-1] in no_time for r in test))


def run(data, splits, uci):
    with ZipFile(io.BytesIO(pinned(uci, UCI, 430418))) as source:
        tr = subprocess.check_output(["gzip", "-dc"], input=source.read("shuttle.trn.Z"))
        te = source.read("shuttle.tst")
    train, test = ([tuple(map(int, line.split())) for line in raw.splitlines() if line.strip()]
                   for raw in (tr, te))
    records = [tuple(map(int, r)) for r in arff_body(pinned(data, DATA, 1538320))]
    if len(train) != 43500 or len(test) != 14500 or len(records) != 58000:
        raise ValueError("unexpected row count")
    if any(len(r) != 10 or not 1 <= r[-1] <= 7 for r in records + train + test):
        raise ValueError("unexpected row width or class")
    if Counter(records) != Counter(train + test):
        raise ValueError("the ARFF multiset does not match the UCI source")
    full = [r[:-1] for r in records]
    no_time = [r[1:-1] for r in records]
    folds = summarize_folds(arff_body(pinned(splits, SPLITS, 9111036)), full, no_time)
    fields = tuple(k for k in folds[0] if k.startswith("test_same_"))
    return dict(task_id=146212, dataset_id=40685, records=len(records),
                uci_train_records=len(train), uci_test_records=len(test),
                matches_uci_train_then_test_order=(records == train + test),
                uci_split_overlap=count_original_overlap(train, test),
                classes=dict(sorted(Counter(r[-1] for r in records).items())),
                distinct_time_values=len({x[0] for x in full}),
                distinct_predictors=len(set(full)), distinct_predictors_without_time=len(set(no_time)),
                sum_across_folds={k: sum(x[k] for x in folds) for k in fields},
                folds=folds, payload_sha256=dict(data=DATA, splits=SPLITS, uci_zip=UCI))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "splits", "uci"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    print(json.dumps(run(args.data, args.splits, args.uci), indent=2))
