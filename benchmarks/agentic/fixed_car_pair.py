"""Development-only Car control: two fixed fits, then choose by validation."""
import argparse
import json
from pathlib import Path
import tempfile

import sklearn

from audit_openml_car import DATA, SPLITS
from local_search_ab_car import recipe_factories
from openml_task3_pilot import (
    OneHotEncoder, SEED, balanced_accuracy_score, joblib, load_committed_models,
    load_fold, make_pipeline, np, read_partition, sha, threadpool_limits,
    train_test_split,
)

FOLDS = (0, 1, 2)
RECIPES = ("tree3", "tree8")


def choose(scores):
    """Choose highest validation score, breaking ties by the fixed recipe order."""
    return max(RECIPES, key=scores.__getitem__)


def run(data, splits):
    if sha(data) != DATA or sha(splits) != SPLITS:
        raise ValueError("input failed Car SHA-256 check")
    factories = recipe_factories()
    records, partitions = [], []
    with tempfile.TemporaryDirectory() as temp, threadpool_limits(limits=1):
        for index in FOLDS:
            folder = Path(temp) / str(index)
            folder.mkdir()
            outer_train, outer_test = load_fold(splits, expected_rows=1728, fold_id=index)
            if any(outer_test & old_test for _, old_test in partitions):
                raise ValueError("held-out rows overlap across official folds")
            partitions.append((folder, outer_test))
            X, y = read_partition(data, outer_train, expected_columns=7)
            train, val = train_test_split(np.arange(len(y)), test_size=.2, stratify=y, random_state=SEED)
            scores, hashes = {}, {}
            for name in RECIPES:
                model = make_pipeline(OneHotEncoder(handle_unknown="ignore"), factories[name]())
                model.fit(X[train], y[train])
                scores[name] = balanced_accuracy_score(y[val], model.predict(X[val]))
                path = folder / (name + ".joblib")
                joblib.dump(model, path)
                hashes[name] = sha(path)
            picked = choose(scores)
            records.append({"fold": index, "train_rows": len(train), "validation_rows": len(val),
                            "test_rows": len(outer_test), "validation_balanced_accuracy": scores,
                            "selected": picked, "selected_sha256": hashes[picked]})
        # Recheck selected model bytes for all folds before parsing any test labels.
        committed = [load_committed_models(folder, {r["selected"]: r["selected_sha256"]})[r["selected"]]
                     for r, (folder, _) in zip(records, partitions)]
        for record, model, (_, test) in zip(records, committed, partitions):
            X, y = read_partition(data, test, expected_columns=7)
            record["test_balanced_accuracy"] = balanced_accuracy_score(y, model.predict(X))
    return {"task_id": 146821, "repeat": 0, "inner_seed": SEED, "fixed_recipes": RECIPES,
            "fits_per_fold": len(RECIPES), "language_model_calls": 0, "threads": 1,
            "data_sha256": DATA, "split_sha256": SPLITS,
            "versions": {"sklearn": sklearn.__version__, "numpy": np.__version__, "joblib": joblib.__version__},
            "folds": records, "mean_test_balanced_accuracy": float(np.mean([r["test_balanced_accuracy"] for r in records]))}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("splits", type=Path)
    args = parser.parse_args()
    try:
        print(json.dumps(run(args.data, args.splits), indent=2))
    except (OSError, ValueError) as exc:
        parser.exit(2, f"error: {exc}\n")
