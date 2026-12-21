"""Exercise the local CLI with fictional cm data mislabeled after a mm export."""
from collections import Counter
import csv
from decimal import Decimal
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[2]
EXAMPLE = ROOT / "examples" / "parcel-routing"
HEADER = ["length_cm", "width_cm"]
THREADS = {k: "1" for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")}


def cli(*args):
    result = subprocess.run([sys.executable, "-m", "agentic_automl", *map(str, args)],
                            env=os.environ | THREADS, cwd=ROOT, capture_output=True,
                            text=True, timeout=60, check=True)
    return json.loads(result.stdout)


def scaled(rows, factor):
    return [[format(Decimal(value) * factor, "f") for value in row] for row in rows]


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(HEADER)
        writer.writerows(rows)


def run():
    train_path = EXAMPLE / "training.csv"
    review_path = EXAMPLE / "comparison.csv"
    with review_path.open(encoding="utf-8", newline="") as f:
        source = csv.DictReader(f)
        if source.fieldnames != HEADER + ["expected_route"]:
            raise ValueError("expected the fictional comparison fixture")
        records = list(source)
    original = [[r[k] for k in HEADER] for r in records]
    millimeters = scaled(original, Decimal(10))
    repaired = scaled(millimeters, Decimal("0.1"))
    truth = [r["expected_route"] for r in records]
    report = {}
    predictions = {}
    with TemporaryDirectory(prefix="trialplot-unit-demo-") as work:
        work = Path(work)
        out = work / "run"
        model = out / "model.joblib"
        cli("run", "--goal", "Route parcels", "--csv", train_path, "--target", "route",
            "--budget", 16, "--seed", 17, "--learners", "logistic", "--output", out)
        model_digest = sha256(model.read_bytes()).hexdigest()
        for name, rows in (("centimeters", original), ("mislabeled_mm", millimeters),
                           ("explicitly_converted_back", repaired)):
            future_csv = work / f"{name}.csv"
            write_csv(future_csv, rows)
            checked = cli("check-bundle", "--bundle", out, "--csv", future_csv)
            if checked["integrity"] != "matches_manifest":
                raise ValueError("model no longer matches its original manifest")
            prediction = cli("predict", "--model", model, "--csv", future_csv,
                             "--trust-local-model")["predictions"]
            predictions[name] = prediction
            report[name] = {
                "input_check": checked["prediction_input"]["status"],
                "rows": len(prediction),
                "correct": sum(p == t for p, t in zip(prediction, truth, strict=True)),
                "predicted_counts": dict(sorted(Counter(prediction).items())),
            }
        if sha256(model.read_bytes()).hexdigest() != model_digest:
            raise ValueError("the handoff experiment changed the model")
    if predictions["explicitly_converted_back"] != predictions["centimeters"]:
        raise ValueError("explicitly converted values did not restore predictions")
    return {"scope": "fictional parcel fixture; no automatic conversion", "model_sha256": model_digest,
            "counts": report, "changed_after_mm_export": sum(
                a != b for a, b in zip(predictions["centimeters"], predictions["mislabeled_mm"], strict=True))}


if __name__ == "__main__":
    print(json.dumps(run(), sort_keys=True, indent=2))
