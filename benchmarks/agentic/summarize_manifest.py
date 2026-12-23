"""Report paired dataset-level balanced accuracy from a completed manifest."""
import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import random
from statistics import mean

from audit_family_roster import audit_family_roster
from audit_split_rows import audit
from validate_manifest import TEMPLATE, parse_json, validate

ARMS = ("T", "B", "F")
DRAWS = 10000
SEED = 88441
MAX_DATASETS = 256


def paired_interval(deltas):
    rng = random.Random(SEED)
    draws = sorted(mean(rng.choices(deltas, k=len(deltas))) for _ in range(DRAWS))

    def percentile(p):
        pos = (len(draws) - 1) * p
        i = int(pos)
        return draws[i] + (pos - i) * (draws[i + 1] - draws[i])

    return {"seed": SEED, "draws": DRAWS, "interval_95": [percentile(.025), percentile(.975)]}



def paired_outcomes(statuses):
    """Count joint completion, not quality or statistical significance."""
    report = {arm: dict.fromkeys(("both_ok", "only_T_ok", "only_comparator_ok", "neither_ok"), 0)
              for arm in ("B", "F")}
    for ok in statuses:
        for arm, counts in report.items():
            if ok["T"]:
                bucket = "both_ok" if ok[arm] else "only_T_ok"
            else:
                bucket = "only_comparator_ok" if ok[arm] else "neither_ok"
            counts[bucket] += 1
    return report


def paired_summary(cells):
    """Reduce validated cells: seeds within folds, folds within datasets."""
    scores = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    observed = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    failures = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    pair_status = defaultdict(lambda: defaultdict(dict))
    counts = {arm: {"ok": 0, "failed": 0} for arm in ARMS}
    for cell in cells:
        key = cell["dataset_id"], cell["dataset_version"]
        arm, fold = cell["arm"], cell["outer_fold"]
        ok = cell["status"] == "ok"
        counts[arm]["ok" if ok else "failed"] += 1
        pair_status[key][fold, cell["seed"]][arm] = ok
        value = cell["balanced_accuracy"] if ok else 0
        scores[key][fold][arm].append(value)
        failures[key][fold][arm].append(int(not ok))
        if ok:
            observed[key][fold][arm].append(value)

    def reduce(folds, arm):
        values = [mean(by_arm[arm]) for _, by_arm in sorted(folds.items()) if by_arm.get(arm)]
        return mean(values) if values else None

    rows = []
    for key in sorted(scores, key=repr):
        by_arm = {arm: reduce(scores[key], arm) for arm in ARMS}
        rows.append({"dataset_id": key[0], "dataset_version": key[1], "scores": by_arm,
                     "success_only": {arm: reduce(observed[key], arm) for arm in ARMS},
                     "paired_completion_counts": paired_outcomes(pair_status[key].values()),
                     "failure_rates": {arm: reduce(failures[key], arm) for arm in ARMS},
                     "delta_T_B": by_arm["T"] - by_arm["B"],
                     "delta_T_F": by_arm["T"] - by_arm["F"]})

    deltas = [row["delta_T_B"] for row in rows]
    if len(deltas) > MAX_DATASETS:
        raise ValueError(f"bootstrap supports at most {MAX_DATASETS} datasets")
    # A diagnostic only: never select a more favorable subset.
    omitted = [mean(deltas[:i] + deltas[i + 1:]) for i in range(len(deltas))] if len(deltas) > 1 else []
    sensitivity = {
        "leave_one_dataset_out": [
            {"dataset_id": row["dataset_id"], "dataset_version": row["dataset_version"],
             "macro_delta_T_B_without_dataset": value}
            for row, value in zip(rows, omitted)
        ],
        "range": [min(omitted), max(omitted)] if omitted else None,
    }
    strong_deltas = [row["delta_T_F"] for row in rows]
    failure_rates = {arm: mean(row["failure_rates"][arm] for row in rows) for arm in ARMS}
    return {
        "datasets": rows,
        "leave_one_dataset_out_sensitivity": sensitivity,
        "macro_scores": {arm: mean(r["scores"][arm] for r in rows) for arm in ARMS},
        "macro_delta_T_B": mean(deltas),
        "bootstrap": paired_interval(deltas),
        "macro_delta_T_F": mean(strong_deltas),
        # Same sorted dataset order and resampling indices as T−B.
        "bootstrap_T_F": paired_interval(strong_deltas),
        "counts": counts,
        "paired_completion_counts": paired_outcomes(
            pair for by_dataset in pair_status.values() for pair in by_dataset.values()),
        "macro_failure_rates": failure_rates,
        "failure_rate_delta_T_B": failure_rates["T"] - failure_rates["B"],
        "failure_rate_delta_T_F": failure_rates["T"] - failure_rates["F"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--registry", type=Path, required=True, help="evaluator-held frozen pair registry")
    parser.add_argument("--ledger", type=Path, help="private evaluator row ledger")
    parser.add_argument("--ledger-sha256", help="independently saved pre-run ledger digest")
    parser.add_argument("--family-roster", type=Path, help="evaluator's dataset-family admission list")
    parser.add_argument("--family-roster-sha256", help="independently saved pre-run family roster digest")
    parser.add_argument("--require-frozen-evidence", action="store_true",
                        help="require the v2 schedule, independent registry pin, rows and family roster")
    parser.add_argument("--registry-sha256", help="independently saved pre-run registry digest")
    args = parser.parse_args()
    if (args.ledger is None) != (args.ledger_sha256 is None):
        parser.error("--ledger and --ledger-sha256 must be supplied together")
    if (args.family_roster is None) != (args.family_roster_sha256 is None):
        parser.error("--family-roster and --family-roster-sha256 must be supplied together")
    if args.require_frozen_evidence and (
            args.ledger is None or args.family_roster is None or args.registry_sha256 is None):
        parser.error("--require-frozen-evidence needs the registry pin, row ledger and family roster")
    row_audit = family_audit = None
    try:
        data = parse_json(args.manifest.read_text(encoding="utf-8"))
        registry = args.registry.read_bytes()
        if args.registry_sha256 is not None and sha256(registry).hexdigest() != args.registry_sha256:
            raise ValueError("pair registry digest differs from the independent pre-run record")
        if args.require_frozen_evidence:
            schedule = parse_json(registry.decode("utf-8"))
            if not isinstance(schedule, dict) or schedule.get("protocol") != "trialplot-frozen-pair-registry-v2":
                raise ValueError("frozen evidence requires the v2 registry with a planned execution order")
        template = parse_json(TEMPLATE.read_text(encoding="utf-8"))
        if args.ledger is not None:
            row_audit = audit(data, template, registry, args.ledger.read_bytes(), args.ledger_sha256)
        else:
            errors = validate(data, template, registry)
            if errors:
                raise ValueError("\n".join(errors))
        if args.family_roster is not None:
            family_audit = audit_family_roster(
                data["cells"], args.family_roster.read_bytes(), args.family_roster_sha256)
        report = paired_summary(data["cells"])
    except (OSError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")
    report["validation"] = "registry_and_row_membership" if row_audit is not None else "registry_coverage"
    if row_audit is not None:
        report["row_audit"] = row_audit
    if family_audit is not None:
        report["family_roster_audit"] = family_audit
    if args.require_frozen_evidence:
        report["frozen_evidence_records_checked"] = True
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
