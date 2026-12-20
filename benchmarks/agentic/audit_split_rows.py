"""Evaluator-only row membership audit for a completed manifest."""
import argparse
from collections import defaultdict
import hashlib
from itertools import combinations
import json
from pathlib import Path

from validate_manifest import TEMPLATE, digest, identity, parse_json, validate

KEY = ("dataset_id", "dataset_version", "outer_fold", "seed")
PARTS = {"train": "train_row_digest", "validation": "validation_row_digest",
         "test": "test_manifest_digest"}
PROTOCOL = "trialplot-sealed-row-ledger-v1"


def row_digest(rows):
    """Hash ordered nonnegative integer IDs as compact JSON plus newline."""
    return hashlib.sha256((json.dumps(rows, separators=(",", ":")) + "\n").encode()).hexdigest()


def norm(value):
    return value.lower().removeprefix("sha256:")


def audit(manifest, template, registry, raw, expected):
    errors = validate(manifest, template, registry)
    if errors:
        raise ValueError("manifest/registry failed validation: " + errors[0])
    pin = hashlib.sha256(raw).hexdigest()
    if (not digest(expected) or pin != norm(expected)
            or pin != norm(manifest["sealed_test_registry_digest"])):
        raise ValueError("row ledger does not match the independent pin and manifest")
    ledger = parse_json(raw.decode("utf-8"))
    if (not isinstance(ledger, dict) or set(ledger) != {"protocol", "pairs"}
            or ledger["protocol"] != PROTOCOL or not isinstance(ledger["pairs"], list)):
        raise ValueError("expected v1 row ledger and pairs array")
    cells = {tuple(c[k] for k in KEY): c for c in manifest["cells"]}
    seen = set()
    seen_folds = set()
    outer_test_rows = defaultdict(set)
    for index, pair in enumerate(ledger["pairs"]):
        where = f"ledger.pairs[{index}]"
        if not isinstance(pair, dict) or set(pair) != set(KEY) | PARTS.keys():
            raise ValueError(f"{where}: expected pair identity and three row lists")
        key = tuple(pair[k] for k in KEY)
        if not (all(identity(v) for v in key[:2]) and all(type(v) is int and v >= 0 for v in key[2:])):
            raise ValueError(f"{where}: invalid pair identity")
        if key not in cells or key in seen:
            raise ValueError(f"{where}: unexpected or duplicate pair")
        seen.add(key)
        sets = {}
        for name in PARTS:
            rows = pair[name]
            if not isinstance(rows, list) or not rows or any(type(v) is not int or v < 0 for v in rows):
                raise ValueError(f"{where}.{name}: expected nonempty list of nonnegative integer IDs")
            sets[name] = set(rows)
            if len(sets[name]) != len(rows):
                raise ValueError(f"{where}.{name}: duplicate IDs")
            if row_digest(rows) != norm(cells[key][PARTS[name]]):
                raise ValueError(f"{where}.{name}: row digest mismatch")
        for left, right in combinations(PARTS, 2):
            if not sets[left].isdisjoint(sets[right]):
                raise ValueError(f"{where}: {left} and {right} overlap")
        dataset, version, fold, _ = key
        fold_key = (dataset, version, fold)
        # The manifest and digest checks above keep a fold's test list
        # unchanged across seeds; check distinct folds once per dataset.
        if fold_key not in seen_folds:
            rows = outer_test_rows[(dataset, version)]
            if not rows.isdisjoint(sets["test"]):
                raise ValueError(f"{where}: test records overlap distinct outer folds")
            rows.update(sets["test"])
            seen_folds.add(fold_key)
    if seen != cells.keys():
        raise ValueError("row ledger is missing registered pairs")
    return {"pairs_checked": len(seen), "row_memberships_disjoint": True,
            "outer_test_folds_checked": len(seen_folds), "outer_test_rows_disjoint": True}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("manifest", "registry", "ledger"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--ledger-sha256", required=True, help="independently saved pre-run ledger digest")
    args = parser.parse_args()
    try:
        result = audit(parse_json(args.manifest.read_text(encoding="utf-8")),
                       parse_json(TEMPLATE.read_text(encoding="utf-8")),
                       args.registry.read_bytes(), args.ledger.read_bytes(), args.ledger_sha256)
    except (OSError, ValueError) as exc:
        parser.exit(2, f"error: {exc}\n")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
