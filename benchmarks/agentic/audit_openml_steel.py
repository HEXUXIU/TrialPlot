"""Check source columns and target leakage for OpenML steel task 9967."""
import argparse
from collections import Counter
import csv
from decimal import Decimal
import io
import json
from pathlib import Path
from zipfile import ZipFile

from audit_openml_car import arff_body, audit_folds, pinned

DATA = "849ba6562a8e053588cd33cd7162696b1a1efabd15e381e8a4605fa25b19bb1a"
SPLITS = "2fbf7eeb58e8dba130f70ee6094626ad5f6d5322a0e6655e3e22584545b9b683"
UCI = "cb8eb9859198b63f053e443513036b401746fa517ef58bd17c846c6741c93919"
WIDTH = 27
GROUPS = ["Pastry", "Z_Scratch", "K_Scatch", "Stains", "Dirtiness", "Bumps", "Other_Faults"]


def reconcile(source, mirror):
    if len(source) != len(mirror):
        raise ValueError("source and mirror row totals differ")
    counts, physical_inputs, labels = Counter(), set(), []
    for a, b in zip(source, mirror, strict=True):
        if len(a) != 34 or len(b) != 34:
            raise ValueError("expected 27 measurements and seven fault indicators")
        values = tuple(map(Decimal, a[:WIDTH]))
        if (not all(x.is_finite() for x in values)
                or values != tuple(map(Decimal, b[:WIDTH]))):
            raise ValueError("source and mirror measurements differ")
        bits = a[WIDTH:]
        label = b[-1]
        if (set(bits) - {"0", "1"} or bits.count("1") != 1
                or bits[:-1] != b[WIDTH:-1]
                or label != ("2" if bits[-1] == "1" else "1")):
            raise ValueError("source one-hot fault and mirror labels differ")
        counts[GROUPS[bits.index("1")]] += 1
        physical_inputs.add(values)
        labels.append(label)
    return labels, counts, len(physical_inputs)


def run(data, splits, uci):
    with ZipFile(io.BytesIO(pinned(uci, UCI, 100890))) as archive:
        declared = archive.read("Faults27x7_var").decode("ascii").split()
        rows = [l.split() for l in archive.read("Faults.NNA").decode("ascii").splitlines() if l.strip()]
    if len(declared) != 34 or declared[WIDTH:] != GROUPS or len(rows) != 1941:
        raise ValueError("unexpected UCI schema or row count")
    mirror = arff_body(pinned(data, DATA, 298345))
    labels, counts, unique = reconcile(rows, mirror)
    return dict(task_id=9967, dataset_id=1504, rows=len(rows),
                rows_match_source_order=True, physical_measurements=WIDTH,
                other_fault_implied_by_six_supplied_outcome_columns=len(labels),
                distinct_measurement_vectors=unique, source_classes=dict(counts),
                binary_classes=dict(sorted(Counter(labels).items())),
                folds=audit_folds(arff_body(pinned(splits, SPLITS, 278256)), labels),
                payload_sha256=dict(data=DATA, splits=SPLITS, uci_zip=UCI))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "splits", "uci"):
        p.add_argument(name, type=Path)
    args = p.parse_args()
    try:
        print(json.dumps(run(args.data, args.splits, args.uci), indent=2))
    except (OSError, ValueError, csv.Error) as exc:
        p.exit(1, f"Steel artifact audit: {exc}\n")
