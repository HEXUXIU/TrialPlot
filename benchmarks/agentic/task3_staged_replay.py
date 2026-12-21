"""One development fold in separate preparation, fit and scoring processes."""
import argparse
from hashlib import sha256
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import joblib
import numpy as np
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder
from threadpoolctl import threadpool_limits

from audit_split_rows import row_digest
from openml_task3_pilot import DATA_SHA, SPLIT_SHA, SEED, load_fold, read_partition, sha
from score_committed_predictions import PREDICTIONS, REFERENCE


def dump(path, value):
    path.write_text(json.dumps(value, separators=(",", ":")) + "\n", encoding="utf-8")


def prepare(data, splits, fit_path, features_path, reference_path):
    if sha(data) != DATA_SHA or sha(splits) != SPLIT_SHA:
        raise ValueError("input failed task 3 SHA-256 check")
    train, test = load_fold(splits)
    x, y = read_partition(data, train)
    inner_fit, _ = train_test_split(np.arange(len(y)), test_size=.2, stratify=y, random_state=SEED)
    dump(fit_path, {"x": x[inner_fit].tolist(), "y": y[inner_fit].tolist()})
    test_x, test_y = read_partition(data, test)
    ids = sorted(test)
    encoding = {str(label): i for i, label in enumerate(np.unique(y))}
    dump(features_path, {"ids": ids, "x": test_x.tolist(), "class_map": encoding})
    dump(reference_path, {"protocol": REFERENCE, "class_count": len(encoding),
                          "rows": [[i, encoding[label]] for i, label in zip(ids, test_y, strict=True)]})
    return sha(reference_path), row_digest(ids)


def fit(fit_path, artifact_path):
    data = json.loads(fit_path.read_text(encoding="utf-8"))
    with threadpool_limits(limits=1):
        model = make_pipeline(
            OneHotEncoder(handle_unknown="ignore"),
            ExtraTreesClassifier(n_estimators=80, n_jobs=1, random_state=SEED),
        )
        model.fit(np.array(data["x"]), data["y"])
        joblib.dump(model, artifact_path)
    return sha(artifact_path)


def predict(artifact_path, trusted_digest, features_path):
    blob = artifact_path.read_bytes()
    # Only here, on bytes produced by this known development trainer.
    # A checksum alone does not make an external pickle trustworthy.
    if sha256(blob).hexdigest() != trusted_digest:
        raise ValueError("the fitted artifact no longer matches the trusted digest")
    model = joblib.load(io.BytesIO(blob))
    held = json.loads(features_path.read_text(encoding="utf-8"))
    with threadpool_limits(limits=1):
        labels = model.predict(np.array(held["x"]))
    return {"protocol": PREDICTIONS, "class_count": len(held["class_map"]),
            "rows": [[row, held["class_map"][label]]
                     for row, label in zip(held["ids"], labels, strict=True)]}


def replay(data, splits):
    with tempfile.TemporaryDirectory(prefix="tp-task3-replay-") as work:
        root = Path(work)
        train = root / "fit.json"
        features = root / "features.json"
        reference = root / "reference.json"
        artifact = root / "trusted-local.joblib"
        prediction_file = root / "predictions.json"
        ref_pin, rows_pin = prepare(data, splits, train, features, reference)
        script = str(Path(__file__).resolve())
        model_pin = subprocess.check_output(
            [sys.executable, script, "_fit", str(train), str(artifact)],
            text=True, timeout=60, cwd=root).strip()
        prediction_bytes = subprocess.check_output(
            [sys.executable, script, "_predict", str(artifact), model_pin, str(features),
             "--trust-replay-artifact"],
            timeout=60, cwd=root)
        prediction_pin = sha256(prediction_bytes).hexdigest()
        prediction_file.write_bytes(prediction_bytes)
        # Test labels are passed to this independent scorer only.
        scorer = str(Path(__file__).with_name("score_committed_predictions.py").resolve())
        ledger = json.loads(subprocess.check_output(
            [sys.executable, scorer, str(reference), str(prediction_file), "--reference-sha256",
             ref_pin, "--test-manifest-digest", rows_pin, "--predictions-sha256", prediction_pin],
            text=True, timeout=60, cwd=root))
        return {**ledger, "task": 3, "fold": 0, "seed": SEED, "model_sha256": model_pin,
                "scope": "development_only_trusted_local_processes"}


if __name__ == "__main__":
    # Internal entry points intentionally receive only the files they use.
    if len(sys.argv) == 4 and sys.argv[1] == "_fit":
        print(fit(Path(sys.argv[2]), Path(sys.argv[3])))
    elif len(sys.argv) >= 2 and sys.argv[1] == "_predict":
        parser = argparse.ArgumentParser(description="Only load artifacts from this trusted local trainer")
        parser.add_argument("artifact", type=Path)
        parser.add_argument("digest")
        parser.add_argument("features", type=Path)
        parser.add_argument("--trust-replay-artifact", required=True, action="store_true")
        args = parser.parse_args(sys.argv[2:])
        print(json.dumps(predict(args.artifact, args.digest, args.features), separators=(",", ":")))
    else:
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument("data", type=Path)
        parser.add_argument("splits", type=Path)
        args = parser.parse_args()
        print(json.dumps(replay(args.data, args.splits), indent=2))
