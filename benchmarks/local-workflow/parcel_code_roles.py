"""Compare two meanings of the same package-code column on fictional data."""
import csv
from itertools import permutations
import json
from pathlib import Path
import random
from tempfile import TemporaryDirectory

import numpy as np

from agentic_automl.core import run

SEEDS = (511, 512, 513)
TYPES = ("envelope", "carton", "tube")


def replay():
    pairs = []
    with TemporaryDirectory(prefix="trialplot-parcel-code-") as tmp:
        base = Path(tmp)
        for seed in SEEDS:
            types = list(TYPES) * 60
            random.Random(seed).shuffle(types)
            reference = None
            for index, codes in enumerate(permutations((1, 2, 3))):
                key = dict(zip(TYPES, codes, strict=True))
                table = base / "parcels.csv"
                with table.open("w", newline="", encoding="utf-8") as stream:
                    writer = csv.writer(stream)
                    writer.writerow(("length", "package_code", "route"))
                    for length, package in enumerate(types, 1):
                        writer.writerow((length, key[package],
                                         "special" if package == "tube" else "regular"))
                scores = {}
                for mode in ("numeric", "categorical"):
                    categories = () if mode == "numeric" else ("package_code",)
                    bundle = base / f"{seed}-{index}-{mode}"
                    report = run(goal="Route fictional parcels", dataset=None, csv_path=table,
                                 target="route", output=bundle, budget=72, batch_size=72,
                                 seed=seed, method="random", names=("logistic",),
                                 categorical_columns=categories)
                    with np.load(bundle / "split.npz") as split:
                        source = split["canonical_to_csv_record"]
                        record_ids = tuple(tuple(source[split[k]].tolist())
                                           for k in ("acquired", "validation", "test"))
                    if reference is None:
                        reference = record_ids
                    if record_ids != reference:
                        raise ValueError("a comparison changed the source records")
                    scores[mode] = report["test"]["balanced_accuracy"]
                pairs.append({"seed": seed, "package_codes": key,
                              "test_records": len(reference[2]), "training_records": len(reference[0]),
                              "balanced_accuracy": scores})
    return {"synthetic": True, "same_records_within_seed": True, "pairs": pairs}


if __name__ == "__main__":
    print(json.dumps(replay(), indent=2))
