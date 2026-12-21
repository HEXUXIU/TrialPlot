"""Summarize decisions for the screened AMLB convenience inventory, not scores."""
import json
from collections import Counter
from pathlib import Path


HERE = Path(__file__).resolve().parent
STATUSES = {"screened_out_as_supplied", "used_for_development", "blocked", "unreviewed"}
PROTOCOL_MINIMUM = 12


def summarize(inventory, ledger, evidence_dir):
    if inventory["suite_id"] != ledger["suite_id"]:
        raise ValueError("inventory and ledger refer to different suites")
    tasks = inventory["tasks"]
    ids = [t["task_id"] for t in tasks]
    if len(set(ids)) != len(ids) or any(t["role"] not in {"dev", "candidate"} for t in tasks):
        raise ValueError("invalid task identities or roles")
    candidates = {t["task_id"]: t for t in tasks if t["role"] == "candidate"}
    seen = set()
    status = Counter()
    for decision in ledger["decisions"]:
        task = decision["task_id"]
        if type(task) is not int or task not in candidates or task in seen:
            raise ValueError("unexpected or duplicate decision")
        seen.add(task)
        state = decision["status"]
        if state not in STATUSES or not decision["reason"].strip():
            raise ValueError("expected an explicit non-eligible screening decision and reason")
        evidence = decision["evidence"]
        if state == "unreviewed":
            if evidence is not None:
                raise ValueError("unreviewed entries must not claim evidence")
        elif (not isinstance(evidence, str) or Path(evidence).name != evidence
              or not (evidence_dir / evidence).is_file()):
            raise ValueError("decision is missing a local evidence file")
        status[state] += 1
    if seen != candidates.keys():
        raise ValueError("candidate without a screening decision")
    families = len({t["family"] for t in candidates.values()})
    return {
        "suite_id": ledger["suite_id"],
        "original_candidates": len(candidates),
        "original_candidate_families": families,
        "by_status": dict(sorted(status.items())),
        "admitted_from_this_inventory": 0,
        "protocol_minimum_datasets": PROTOCOL_MINIMUM,
        "minimum_shortfall_even_if_all_original_families_qualified": max(0, PROTOCOL_MINIMUM - families),
    }


if __name__ == "__main__":
    inv = json.loads((HERE / "openml-candidate-suite.json").read_text())
    decisions = json.loads((HERE / "screening-decisions.json").read_text())
    print(json.dumps(summarize(inv, decisions, HERE.parent), indent=2))
