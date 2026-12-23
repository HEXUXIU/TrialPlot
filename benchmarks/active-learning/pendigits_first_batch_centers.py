"""First-batch cluster representatives; PenDigits development writers only."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
from sklearn.metrics import balanced_accuracy_score
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

# Reuse the pinned official training-only parser and existing writer folds.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "agentic"))
from pendigits_writer_dev import ARCHIVE_SHA256, folds, read_training

from native_first_batch_centers import POLICIES, centers
from native_first_batch_fit import BUDGETS, SEEDS, fit_one, orders


def run(archive):
    rows, writers = read_training(archive)
    table = np.array(rows, dtype=np.int64)
    records = []
    with threadpool_limits(limits=1):
        for fold, test in enumerate(folds(writers)):
            mask = np.ones(len(rows), dtype=bool)
            mask[list(test)] = False
            pool = table[mask]
            held = table[list(test)]
            x, y = pool[:, :-1], pool[:, -1]
            scaled = StandardScaler().fit_transform(x)
            for seed in SEEDS[:8]:
                previous = orders(x, scaled, seed)
                for budget in BUDGETS:
                    selections = [s[:budget] for s in previous] + [centers(scaled, budget, seed)]
                    arms = []
                    for chosen in selections:
                        assert len(chosen) == len(set(chosen)) == budget
                        pred = fit_one(x, y, chosen, held[:, :-1])
                        arms.append([int(len(np.unique(y[chosen]))),
                                     float(balanced_accuracy_score(held[:, -1], pred))])
                    records.append([fold, seed, budget, *arms])
    return {"scope": "development_writer_separated_official_training_only_no_final_claim",
            "archive_sha256": ARCHIVE_SHA256,
            "columns": ["fold", "seed", "training_labels", *POLICIES],
            "arm_values": ["classes_seen", "development_balanced_accuracy"],
            "records": records}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()
    print(json.dumps(run(args.archive), separators=(",", ":")))
