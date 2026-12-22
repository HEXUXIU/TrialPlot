"""Check the pinned KC1 rows and official folds for feature collisions; no scoring."""
import argparse
from collections import Counter
import csv
from decimal import Decimal, InvalidOperation
import json
from pathlib import Path

from audit_openml_car import arff_body, pinned
from audit_openml_cnae import collision_summary

DATA = "fe0ea9ab3977bf3d2411dc72eefed2462ef4bf750a77668bdcf2acbb351c521d"
SPLITS = "c7fa86d84d36f08c1eb3183a649dce8f7ab7c7d626095c27034e2fb010f767ad"


def parse_rows(raw):
    features, labels = [], []
    for row in arff_body(raw):
        if len(row) != 22 or row[-1] not in {"false", "true"}:
            raise ValueError("unexpected record width or label")
        try:
            vector = tuple(map(Decimal, row[:-1]))
        except InvalidOperation:
            raise ValueError("expected complete numeric predictors") from None
        if not all(value.is_finite() for value in vector):
            raise ValueError("expected complete finite predictors")
        features.append(vector)
        labels.append(row[-1])
    return features, labels


def run(data, splits):
    x, y = parse_rows(pinned(data, DATA, 167423))
    roles = arff_body(pinned(splits, SPLITS, 303273))
    if len(x) != 2109:
        raise ValueError("unexpected record count")
    report = collision_summary(x, y, roles)
    return {
        "task_id": 3917, "openml_dataset_id": 1067, "version": 1,
        "rows": len(x), "predictor_columns": 21, "class_counts": dict(sorted(Counter(y).items())),
        "test_occurrences_with_identical_training_features": sum(
            fold["test_rows_with_identical_training_features"] for fold in report["folds"]
        ),
        **report, "payload_sha256": {"data": DATA, "splits": SPLITS},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("splits", type=Path)
    args = parser.parse_args()
    try:
        print(json.dumps(run(args.data, args.splits), indent=2))
    except (OSError, ValueError, csv.Error) as exc:
        parser.exit(2, f"KC1 audit: {exc}\n")
