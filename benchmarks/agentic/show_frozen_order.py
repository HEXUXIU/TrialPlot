"""Print evaluator-frozen v2 schedule before running or evaluating any arm."""
import argparse
import hashlib
import json
from pathlib import Path

from validate_manifest import parse_json, registry_spec


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("registry", type=Path)
    args = parser.parse_args()
    try:
        raw = args.registry.read_bytes()
        registry = parse_json(raw.decode("utf-8"))
        seed = registry.get("order_seed") if isinstance(registry, dict) else None
        digest = hashlib.sha256(raw).hexdigest()
        errors = []
        _, planned = registry_spec(raw, digest, errors, order_seed=seed)
        if errors or planned is None:
            parser.exit(1, "\n".join(errors or ["a v2 frozen registry is required"]) + "\n")
        print(json.dumps({"dataset_registry_digest": digest, "order_seed": seed, "pairs": [
            dict(dataset_id=k[0], dataset_version=k[1], outer_fold=k[2], seed=k[3],
                 stratum=v[0], pair_order=v[1]) for k, v in planned.items()
        ]}, indent=2))
    except (OSError, UnicodeError, ValueError) as exc:
        parser.exit(1, f"frozen order: {exc}\n")


if __name__ == "__main__":
    main()
