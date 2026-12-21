"""Development stress test: noise enters acquisition geometry only."""
import json

import numpy as np
from threadpoolctl import threadpool_limits

from diverse_batch_probe import DATASETS, probe


def main():
    with threadpool_limits(limits=1):
        for dataset, load, initial, budget, batches in DATASETS:
            # Predeclare the larger batch; fewer chances to correct a poor batch.
            batch = max(batches)
            control = probe(load, initial, budget, (batch,),
                            methods=("entropy", "entropy_spread"))
            for row in control:
                print(json.dumps(dict(row, dataset=dataset, nuisance_columns=0)))
            for width in (64, 256):
                stressed = probe(load, initial, budget, (batch,), distance_noise=width,
                                 methods=("entropy", "entropy_spread"))
                for original, new in zip(control, stressed, strict=True):
                    for key in ("seed", "batch", "method", "initial_sha256", "test_sha256",
                                "validation_labels"):
                        if original[key] != new[key]:
                            raise RuntimeError(f"unmatched {key}")
                    if new["method"] == "entropy" and original != new:
                        raise RuntimeError("geometry-only perturbation changed plain entropy")
                    print(json.dumps(dict(new, dataset=dataset, nuisance_columns=width)))


if __name__ == "__main__":
    main()
