"""Show how a field filled in after review can inflate a held-out score."""
import argparse
import csv
import json
from pathlib import Path
import random
from statistics import mean
from tempfile import TemporaryDirectory

import numpy as np

from agentic_automl.core import check_csv, run

SEEDS = (401, 402, 403, 404, 405)


def replay(*, with_exceptions=False):
    results = []
    with TemporaryDirectory(prefix="trialplot-after-review-") as tmp:
        base = Path(tmp)
        for seed in SEEDS:
            answer = ["routine", "review"] * 80
            random.Random(seed).shuffle(answer)
            counts = dict.fromkeys(set(answer), 0)
            # Flip the later code family on 8 of each label’s 80 records.
            exceptions = random.Random(seed + 10_000)
            flip = {label: set(exceptions.sample(range(1, 81), 8))
                    for label in sorted(counts)} if with_exceptions else {}
            table = base / f"fixture-{seed}.csv"
            with table.open("w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(("length", "later_status", "answer"))
                for length, label in enumerate(answer, 1):
                    counts[label] += 1
                    # Invented resolution status: two possible codes per answer.
                    routine_code = (label == "routine") != (counts[label] in flip.get(label, ()))
                    code = ("a", "b") if routine_code else ("c", "d")
                    writer.writerow((length, code[counts[label] % 2], label))
            common = dict(goal="Inspect fictional parcels", dataset=None, csv_path=table,
                          target="answer", budget=64, batch_size=64, seed=seed,
                          method="random", names=("logistic",))
            observations = {}
            for arm, features in (
                ("with_later_status", {"categorical_columns": ("later_status",)}),
                ("measure_only", {"ignored_columns": ("later_status",)}),
            ):
                bundle = base / f"{seed}-{arm}"
                pre = check_csv(table, "answer", seed=seed, **features)
                report = run(output=bundle, **common, **features)
                with np.load(bundle / "split.npz") as ledgers:
                    indices = {k: ledgers["canonical_to_csv_record"][ledgers[k]].tolist()
                               for k in ("acquired", "validation", "test")}
                lookup = pre.get("feature_check", {}).get("repeated_answer_lookups")
                observations[arm] = indices, {"balanced_accuracy": report["test"]["balanced_accuracy"],
                                              "lookup_columns": lookup["first_input_column_positions"] if lookup else []}
            with_status, only_measure = observations.values()
            if with_status[0] != only_measure[0]:
                raise ValueError("the two arms must use the same training and evaluation records")
            results.append({"seed": seed, "held_out": len(with_status[0]["test"]),
                            "labels_used_for_training": len(with_status[0]["acquired"]),
                            "with_later_status": with_status[1], "measure_only": only_measure[1]})
    result = {"synthetic": True, "same_records_per_pair": True, "pairs": results,
            "mean_balanced_accuracy": {a: mean(r[a]["balanced_accuracy"] for r in results)
                                       for a in ("with_later_status", "measure_only")}}
    if with_exceptions:
        result["later_code_exceptions_per_fixture"] = 16
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--with-exceptions", action="store_true",
                        help="flip the later code for 10%% of records per answer")
    args = parser.parse_args()
    print(json.dumps(replay(with_exceptions=args.with_exceptions), indent=2))
