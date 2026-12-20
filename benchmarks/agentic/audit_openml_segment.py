"""Check Segment lineage and lower-bound source-image overlap without fitting."""
import argparse
from collections import Counter
import csv
import io
import json
from pathlib import Path
from zipfile import ZipFile

from audit_openml_car import arff_body, pinned
from audit_openml_cnae import collision_summary

DATA = "b76c6dd73f9fdbf0cbc9cf76faacd65847bd7dc16a79894cc0a554dbf9210297"
SPLITS = "174dd72f0660820909c3f39d43476b26da8a4cf552bdea9b11538b1b593f5394"
UCI = "41bc174b5a27df2c8644b634cfe52a41d89745432a5a44c9a35848455ce874d7"
LABELS = dict(zip("1234567", "brickface sky foliage cement window path grass".split()))


def shared_source_bound(test_sizes, source_count):
    """Complete complementary folds where each row is held out exactly once."""
    # A source can be absent from training only if every one of its rows falls
    # in the same test fold. At most source_count folds can contain such rows.
    sizes = sorted(test_sizes, reverse=True)
    return sum(sizes[source_count:])


def verify_mirror(rows, source):
    if len(rows) != len(source):
        raise ValueError("row count differs from Statlog payload")
    for mirror, original in zip(rows, source):
        if (len(mirror) != 20 or len(original) != 20
                or mirror[-1] != LABELS.get(original[-1])
                or any(float(a) != float(format(float(b), ".6g"))
                       for a, b in zip(mirror[:-1], original[:-1]))):
            raise ValueError("mirror differs in row order, label, or six-digit numeric value")


def run(data, splits, uci):
    rows = arff_body(pinned(data, DATA, 307693))
    with ZipFile(io.BytesIO(pinned(uci, UCI, 115100))) as source:
        original = [r.split() for r in source.read("segment.dat").decode("ascii").splitlines()
                    if r.strip()]
    verify_mirror(rows, original)
    labels = [r[-1] for r in rows]
    features = [tuple(map(float, row[:-1])) for row in rows]
    if len(rows) != 2310 or Counter(labels) != dict.fromkeys(LABELS.values(), 330):
        raise ValueError("unexpected row or class counts")
    fold_rows = arff_body(pinned(splits, SPLITS, 333226))
    result = collision_summary(features, labels, fold_rows)
    return {
        "task_id": 146822, "openml_dataset_id": 40984, "version": 3,
        "rows": len(rows), "predictor_columns": 19,
        "source_rows_match_in_order_at_six_significant_digits": True,
        "source_images_per_uci_documentation": 7,
        "source_image_ids_in_payload": False,
        "min_test_occurrences_sharing_source_image_with_train_across_all_folds":
            shared_source_bound([f["test"] for f in result["folds"]], 7),
        **result,
        "payload_sha256": {"data": DATA, "splits": SPLITS, "uci_statlog_zip": UCI},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "splits", "uci"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    try:
        print(json.dumps(run(args.data, args.splits, args.uci), indent=2))
    except (OSError, ValueError, csv.Error) as exc:
        parser.exit(2, f"Segment audit: {exc}\n")
