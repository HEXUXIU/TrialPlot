"""Single synthetic mechanism probe; outputs aggregate per-seed rows, no dataset."""
import json
import time

import numpy as np
from sklearn import __version__ as sklearn_version
from sklearn.metrics import balanced_accuracy_score
from sklearn.neighbors import KNeighborsClassifier
from threadpoolctl import threadpool_limits


def collect(seed):
    rng = np.random.default_rng(seed)
    y = np.repeat([0, 1], 100)
    x = rng.normal(size=(200, 1, 8)) + rng.normal(scale=.02, size=(200, 5, 8))
    assert np.unique(x.reshape(-1, 8), axis=0).shape[0] == 1000
    groups = [rng.permutation(np.flatnonzero(y == label)) for label in (0, 1)]
    test = np.concatenate([g[:20] for g in groups])
    shared = np.concatenate([g[20:40] for g in groups])
    non_test = np.concatenate([g[40:60] for g in groups])
    assert not np.intersect1d(test, np.r_[shared, non_test]).size
    starts = {"sibling_overlap": np.r_[test, shared], "group_held": np.r_[non_test, shared]}
    outcomes = []
    for case in ("fingerprint_only", "stable_signal"):
        z = x if case == "fingerprint_only" else np.concatenate(
            [x, (20 * y[:, None, None] + rng.normal(scale=.1, size=(200, 5, 1)))], axis=2
        )
        for split, pool in starts.items():
            assert np.array_equal(np.bincount(y[pool]), [40, 40])
            # Row 0 is scored; distinct row 1 of any allowed specimen is fitted.
            assert not np.intersect1d(test * 5, pool * 5 + 1).size
            start = time.monotonic()
            model = KNeighborsClassifier(n_neighbors=1, n_jobs=1, algorithm="brute")
            model.fit(z[pool, 1], y[pool])
            ba = balanced_accuracy_score(y[test], model.predict(z[test, 0]))
            outcomes.append(dict(seed=seed, case=case, split=split,
                                 exact_duplicate_rows=0, n_train=80, n_test=40,
                                 overlapping_specimens=int(np.intersect1d(pool, test).size),
                                 balanced_accuracy=ba, seconds=time.monotonic() - start))
    return outcomes


if __name__ == "__main__":
    print(json.dumps({"record": "environment", "sklearn": sklearn_version, "numpy": np.__version__}))
    with threadpool_limits(limits=1):
        for seed in (201, 202, 203, 204, 205):
            for row in collect(seed):
                print(json.dumps(row))
