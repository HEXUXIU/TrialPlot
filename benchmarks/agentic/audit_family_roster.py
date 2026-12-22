"""Compare validated trial cells with an independently frozen evaluator roster."""
from hashlib import sha256
import re

from validate_manifest import identity, parse_json


def audit_family_roster(cells, raw, expected_digest):
    if sha256(raw).hexdigest() != expected_digest:
        raise ValueError("family roster digest differs from the independent pre-run record")
    roster = parse_json(raw.decode("utf-8"))
    if (not isinstance(roster, dict) or set(roster) != {"protocol", "datasets"}
            or roster["protocol"] != "trialplot-family-roster-v1"
            or not isinstance(roster["datasets"], list) or not roster["datasets"]):
        raise ValueError("expected a v1 family roster with a nonempty dataset list")

    seen, families = set(), set()
    for row in roster["datasets"]:
        if not isinstance(row, dict) or set(row) != {"dataset_id", "dataset_version", "family", "role"}:
            raise ValueError("invalid family roster entry")
        key = row["dataset_id"], row["dataset_version"]
        if not all(identity(v) and (not isinstance(v, str) or v == v.strip()) for v in key):
            raise ValueError("invalid family roster dataset identity")
        family = row["family"]
        if not isinstance(family, str) or not re.fullmatch(r"[a-z0-9][a-z0-9-]{0,79}", family):
            raise ValueError("expected a canonical lowercase family identifier")
        if row["role"] != "confirmatory":
            raise ValueError("family roster contains a non-confirmatory entry")
        if key in seen:
            raise ValueError("duplicate dataset in family roster")
        if family in families:
            raise ValueError("source family is represented by more than one dataset")
        seen.add(key)
        families.add(family)

    if seen != {(c["dataset_id"], c["dataset_version"]) for c in cells}:
        raise ValueError("family roster dataset versions do not exactly cover the completed trial")
    return {"listed_confirmatory_datasets": len(seen), "distinct_listed_families": len(families)}
