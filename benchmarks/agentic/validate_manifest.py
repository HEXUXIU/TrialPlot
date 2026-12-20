"""Validate a completed TrialPlot v1 trial manifest (stdlib only)."""
import argparse
import collections
import hashlib
import json
import math
from pathlib import Path
import re
import sys

TEMPLATE = Path(__file__).with_name("trial-manifest.template.json")
PLACEHOLDERS = {"tbd", "todo", "unset", "placeholder", "unknown", "n/a", "null"}


def filled(value):
    return isinstance(value, str) and bool(value.strip()) and (
        value.strip().lower() not in PLACEHOLDERS and not value.startswith("<")
    )


def number(value):
    return type(value) in (int, float) and (type(value) is int or math.isfinite(value))


def digest(value):
    return isinstance(value, str) and bool(re.fullmatch(r"(?:sha256:)?[a-fA-F0-9]{64}", value))


def identity(value):
    return (type(value) is int and value >= 0) or filled(value)


def validate(data, template, registry=None):
    errors = []

    def require(condition, field, message):
        if not condition:
            errors.append(f"{field}: {message}")

    def object_at(parent, field):
        result = parent.get(field)
        require(isinstance(result, dict), field, "expected object")
        return result if isinstance(result, dict) else {}

    if not isinstance(data, dict):
        return ["manifest: expected object"]
    for field in ("protocol", "primary", "cell_contract"):
        require(data.get(field) == template[field], field, "must match the v1 template")
    require(data.get("state") == "completed", "state", "must be completed (not a template)")
    commit = data.get("source_commit")
    require(isinstance(commit, str) and bool(re.fullmatch(r"(?:[0-9a-f]{40}|[0-9a-f]{64})", commit)),
            "source_commit", "expected full Git object ID")
    for field in ("dataset_registry_digest", "sealed_test_registry_digest"):
        require(digest(data.get(field)), field, "expected SHA-256")
    for field in ("outer_folds_per_dataset", "minimum_datasets", "order_seed"):
        val = data.get(field)
        require(type(val) is int and val >= (0 if field == "order_seed" else template[field]),
                field, "expected integer meeting the v1 minimum")
    for section, fields in (
        ("base_model", ("checkpoint", "revision", "backend")),
        ("fixed_baseline", ("name", "version", "preset")),
    ):
        obj = object_at(data, section)
        for field in fields:
            require(filled(obj.get(field)), f"{section}.{field}", "expected concrete value")
        if section == "base_model":
            decoding = obj.get("decoding")
            require(isinstance(decoding, dict) and bool(decoding), "base_model.decoding",
                    "expected non-empty decoding settings")
    prompts = object_at(data, "arm_prompt_digests")
    for arm in ("T", "B"):
        require(digest(prompts.get(arm)), f"arm_prompt_digests.{arm}", "expected SHA-256")
    caps = object_at(data, "caps")
    valid_caps = {}
    for key in template["caps"]:
        value = caps.get(key)
        valid = number(value) and value > 0 if key == "wall_seconds" else type(value) is int and value >= (0 if key == "gpu" else 1)
        require(valid, f"caps.{key}", "expected positive cap (GPU count can be zero)")
        if valid:
            valid_caps[key] = value
    cells = data.get("cells")
    if not isinstance(cells, list) or not cells:
        return errors + ["cells: expected non-empty array"]

    pairs = collections.defaultdict(dict)
    folds = collections.defaultdict(dict)
    versions = collections.defaultdict(set)
    strata = collections.defaultdict(collections.Counter)
    allowed_status = template["cell_contract"]["status_values"]
    keys = template["cell_contract"]["key"]

    def norm_digest(value):
        return value.lower().removeprefix("sha256:") if digest(value) else None

    for index, cell in enumerate(cells):
        path = f"cells[{index}]"
        if not isinstance(cell, dict):
            errors.append(f"{path}: expected object")
            continue
        def check(condition, field, message):
            require(condition, f"{path}.{field}", message)
        for field in keys + template["cell_contract"]["required"]:
            check(field in cell, field, "missing")
        ds, version, fold, seed, arm = (cell.get(field) for field in keys)
        good_id = identity(ds) and identity(version) and type(fold) is int and fold >= 0 and type(seed) is int and seed >= 0 and arm in ("T", "B", "F")
        check(good_id, "key", "expected dataset/version, nonnegative integer fold/seed, arm T, B, or F")
        stratum = cell.get("stratum")
        order = cell.get("pair_order")
        check(filled(stratum), "stratum", "expected concrete stratum")
        check(order in ("T-B", "B-T"), "pair_order", "expected T-B or B-T")
        split_fields = ("train_row_digest", "validation_row_digest", "test_manifest_digest")
        splits = tuple(norm_digest(cell.get(field)) for field in split_fields)
        for field, value in zip(split_fields, splits):
            check(value is not None, field, "expected SHA-256")
        check(len(set(splits)) == 3, "split_digests", "train, validation, test digests must differ")
        if good_id:
            pair = pairs[(ds, version, fold, seed)]
            check(arm not in pair, "arm", "duplicate cell")
            pair[arm] = (stratum, order, splits)
            versions[ds].add(version)
            per_fold = folds[(ds, version)]
            if fold in per_fold:
                check(per_fold[fold] == splits[2], "test_manifest_digest", "outer test changed across seeds/arms")
            per_fold[fold] = splits[2]
        status = cell.get("status")
        check(status in allowed_status, "status", "unknown status")
        for field in ("wall_seconds", "cpu_seconds", "max_rss_bytes", "input_tokens", "output_tokens", "model_calls"):
            value = cell.get(field)
            valid = number(value) if field.endswith("_seconds") else type(value) is int
            check(valid and value >= 0, field, "expected nonnegative measurement")
        accuracy, loss = cell.get("balanced_accuracy"), cell.get("log_loss")
        artifact = cell.get("artifact_digest")
        reason = cell.get("failure_reason")
        if status == "ok":
            for field, cap in (
                ("wall_seconds", "wall_seconds"), ("max_rss_bytes", "ram_bytes"),
                ("input_tokens", "input_tokens"), ("output_tokens", "output_tokens"),
                ("model_calls", "model_calls"),
            ):
                value = cell.get(field)
                if cap in valid_caps and number(value):
                    check(value <= valid_caps[cap], field,
                          f"successful run reports more than caps.{cap}")
            check(number(accuracy) and 0 <= accuracy <= 1, "balanced_accuracy", "expected score in [0,1]")
            check(digest(artifact), "artifact_digest", "expected SHA-256 for successful run")
            check(reason is None, "failure_reason", "must be null for successful run")
            check(loss is None or (number(loss) and loss >= 0), "log_loss", "expected null or nonnegative score")
        elif status in allowed_status:
            check(number(accuracy) and accuracy == 0, "balanced_accuracy", "failed cell must score zero")
            check(loss is None, "log_loss", "must be null for failed run")
            check(filled(reason), "failure_reason", "expected concrete failure reason")
            check(artifact is None or digest(artifact), "artifact_digest", "expected null or SHA-256")
    minimum = data.get("minimum_datasets")
    if type(minimum) is int:
        require(len(versions) >= minimum, "cells", f"need at least {minimum} distinct datasets")
    needed_folds = data.get("outer_folds_per_dataset")
    for ds, seen in versions.items():
        require(len(seen) == 1, f"dataset {ds}", "mixed dataset versions")
    for key, per_fold in folds.items():
        if type(needed_folds) is int:
            require(len(per_fold) == needed_folds, f"dataset {key}", f"expected {needed_folds} distinct outer folds")
        require(len(set(per_fold.values())) == len(per_fold), f"dataset {key}", "same test manifest reused across folds")
    for key, arms in pairs.items():
        if set(arms) != {"T", "B", "F"}:
            errors.append(f"pair {key}: expected exactly T, B, and F")
            continue
        require(arms["T"] == arms["B"] == arms["F"], f"pair {key}", "stratum, pair order or split digests differ")
        stratum, order, _ = arms["T"]
        if filled(stratum) and order in ("T-B", "B-T"):
            strata[stratum][order] += 1
    for stratum, orders in strata.items():
        require(abs(orders["T-B"] - orders["B-T"]) <= 1, f"stratum {stratum}", "pair order is not counterbalanced")
    if registry is not None:
        expected, planned = registry_spec(registry, data.get("dataset_registry_digest"), errors,
                                          order_seed=data.get("order_seed"))
        if expected is not None:
            for key in sorted(expected - pairs.keys(), key=repr):
                errors.append(f"registry: missing pair {key}")
            for key in sorted(pairs.keys() - expected, key=repr):
                errors.append(f"registry: unexpected pair {key}")
        if planned is not None:
            for key, assignment in planned.items():
                for arm, (stratum, order, _) in pairs.get(key, {}).items():
                    require((stratum, order) == assignment, f"registry pair {key} arm {arm}",
                            "stratum or execution order differs from frozen schedule")
    return errors


def registry_spec(raw, declared_digest, errors, *, order_seed=None):
    if not digest(declared_digest) or hashlib.sha256(raw).hexdigest() != declared_digest.lower().removeprefix("sha256:"):
        errors.append("registry: file SHA-256 does not match dataset_registry_digest")
        return None, None
    registry = parse_json(raw.decode("utf-8"))
    protocol = registry.get("protocol") if isinstance(registry, dict) else None
    version2 = protocol == "trialplot-frozen-pair-registry-v2"
    top = {"protocol", "pairs", "order_seed"} if version2 else {"protocol", "pairs"}
    if (protocol not in ("trialplot-frozen-pair-registry-v1", "trialplot-frozen-pair-registry-v2")
            or set(registry) != top or not isinstance(registry["pairs"], list) or not registry["pairs"]):
        errors.append("registry: expected v1 or v2 protocol and a non-empty pairs array")
        return None, None
    if version2 and (type(registry["order_seed"]) is not int or registry["order_seed"] < 0
                     or type(order_seed) is not int or registry["order_seed"] != order_seed):
        errors.append("registry: manifest order_seed must match the frozen nonnegative integer seed")
        return None, None
    fields = ("dataset_id", "dataset_version", "outer_fold", "seed")
    required = (*fields, "stratum") if version2 else fields
    expected = set()
    groups = collections.defaultdict(list)
    dataset_strata = {}
    for index, row in enumerate(registry["pairs"]):
        where = f"registry.pairs[{index}]"
        if not isinstance(row, dict) or set(row) != set(required):
            errors.append(f"{where}: expected fields {', '.join(required)}")
            continue
        ds, version, fold, seed = key = tuple(row[field] for field in fields)
        if not (identity(ds) and identity(version) and type(fold) is int and fold >= 0
                and type(seed) is int and seed >= 0):
            errors.append(f"{where}: invalid dataset/version/fold/seed")
            continue
        if key in expected:
            errors.append(f"{where}: duplicate registry pair {key}")
            continue
        expected.add(key)
        if version2:
            stratum = row["stratum"]
            if not filled(stratum) or stratum != stratum.strip():
                errors.append(f"{where}: expected a concrete stratum without surrounding whitespace")
                continue
            if dataset_strata.setdefault(ds, stratum) != stratum:
                errors.append(f"{where}: dataset changes strata across pairs")
            groups[stratum].append(key)

    if not version2:
        return expected, None
    return expected, {
        key: (stratum, order)
        for stratum, keys in sorted(groups.items())
        for key, order in stratum_schedule(keys, stratum, order_seed)
    }


def stratum_schedule(keys, stratum, seed):
    """Benchmark order only: seeded stable permutation, then alternate arms."""
    def ticket(domain, key):
        raw = json.dumps([domain, seed, stratum, key], ensure_ascii=True,
                         separators=(",", ":")).encode("ascii")
        return hashlib.sha256(raw).digest(), raw

    first = ticket("trialplot-order-start-v1", None)[0][0] & 1
    for i, key in enumerate(sorted(keys, key=lambda k: ticket("trialplot-order-sort-v1", k))):
        yield key, ("T-B", "B-T")[(first + i) % 2]


def parse_json(text):
    def unique(items):
        out = {}
        for key, value in items:
            if key in out:
                raise ValueError(f"duplicate JSON key: {key}")
            out[key] = value
        return out
    def invalid_constant(value):
        raise ValueError(f"invalid JSON numeric constant: {value}")
    return json.loads(text, object_pairs_hook=unique,
                      parse_constant=invalid_constant)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--registry", type=Path, help="check exact coverage against an evaluator-held registry")
    args = parser.parse_args()
    try:
        registry = args.registry.read_bytes() if args.registry is not None else None
        errors = validate(parse_json(args.manifest.read_text(encoding="utf-8")),
                          parse_json(TEMPLATE.read_text(encoding="utf-8")), registry=registry)
    except (OSError, UnicodeError, ValueError) as exc:
        errors = [str(exc)]
    if errors:
        for error in errors:
            print(error, file=sys.stderr)
        return 1
    print("Manifest valid (structure and registry coverage)." if args.registry is not None
          else "Manifest valid (structural checks only).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
