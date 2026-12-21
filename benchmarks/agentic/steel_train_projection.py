"""Build a checked, measurements-only TRAIN export from pinned Steel data."""
import argparse
from collections import Counter
import csv
import hashlib
import io
import json
from pathlib import Path

from audit_openml_car import arff_body, audit_folds, pinned
from audit_openml_steel import DATA, SPLITS, WIDTH


def project(records, split_rows, fold):
    if not 0 <= fold < 10:
        raise ValueError("expected fold 0–9")
    labels = [row[-1] for row in records]
    if set(labels) != {"1", "2"} or any(len(row) != 34 for row in records):
        raise ValueError("unexpected source columns or classes")
    audit_folds(split_rows, labels)
    chosen = sorted(int(i) for role, i, _, f in split_rows
                    if int(f) == fold and role == "TRAIN")
    out = io.StringIO(newline="")
    w = csv.writer(out, lineterminator="\n")
    w.writerow([f"V{i}" for i in range(1, WIDTH + 1)] + ["target"])
    w.writerows([*records[i][:WIDTH], records[i][-1]] for i in chosen)
    return out.getvalue().encode("ascii"), {
        "fold": fold, "official_train_rows": len(chosen),
        "measurement_columns": WIDTH, "excluded_outcome_columns": 6,
        "training_class_counts": dict(sorted(Counter(labels[i] for i in chosen).items())),
    }


def run(data, splits, fold, output):
    payload, report = project(arff_body(pinned(data, DATA, 298345)),
                              arff_body(pinned(splits, SPLITS, 278256)), fold)
    with output.open("xb") as f:
        f.write(payload)
    return {**report, "projected_csv_sha256": hashlib.sha256(payload).hexdigest()}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "splits", "output"):
        p.add_argument(name, type=Path)
    p.add_argument("--fold", type=int, default=0)
    args = p.parse_args()
    try:
        print(json.dumps(run(args.data, args.splits, args.fold, args.output), indent=2))
    except (OSError, ValueError, csv.Error) as exc:
        p.exit(2, f"Steel projection: {exc}\n")
