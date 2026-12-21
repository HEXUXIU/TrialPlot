"""Exercise the actual local CLI on a known post-outcome-field trap."""
import csv
import hashlib
import json
import os
from pathlib import Path
from random import Random
import subprocess
import sys
import tempfile


def inputs(path, *, signal):
    features, answers = Random(8401), [0, 1] * 150
    Random(8402).shuffle(answers)
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["measurement", "noise", "resolution_code", "needs_review"])
        for shuffled in answers:
            a, b = (features.uniform(-1, 1) for _ in range(2))
            answer = int(a > 0) if signal else shuffled
            writer.writerow([format(a, ".12f"), format(b, ".12f"), answer, answer])


def cli(*args):
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
    completed = subprocess.run(
        [sys.executable, "-m", "agentic_automl", *map(str, args)],
        text=True, capture_output=True, env=env, timeout=30, check=False,
    )
    if completed.returncode:
        raise RuntimeError(f"{args[0]} failed: {completed.stderr.strip()}")
    return json.loads(completed.stdout)


def run(path, out, seed, *, exclude):
    flags = ["--ignore-column", "resolution_code"] if exclude else []
    report = cli("run", "--goal", "Flag fictional rows for review", "--csv", path,
                 "--target", "needs_review", "--seed", seed, "--output", out,
                 "--budget", 120, "--batch-size", 40, "--strategy", "random",
                 "--learners", "logistic", "--min-balanced-accuracy", ".80", *flags)
    manifest = json.loads((out / "model-manifest.json").read_text())
    if ("resolution_code" in manifest["input_columns"]) == exclude:
        raise RuntimeError("export schema doesn't honor the input selection")
    return {"balanced_accuracy": report["test"]["balanced_accuracy"],
            "majority_baseline": report["held_out_baseline"]["balanced_accuracy"],
            "acceptance": report["acceptance"]["status"], "test_examples": report["test"]["size"],
            "training_labels": report["label_budget"], "validation_labels": report["validation_labels"],
            "split_sha256": hashlib.sha256((out / "split.npz").read_bytes()).hexdigest(),
            "input_columns": manifest["input_columns"]}


def main():
    with tempfile.TemporaryDirectory(prefix="trialplot-after-outcome-") as tmp:
        root = Path(tmp)
        control, signal = root / "no-signal.csv", root / "signal.csv"
        inputs(control, signal=False)
        inputs(signal, signal=True)
        for seed in range(601, 606):
            retained = run(control, root / f"retained-{seed}", seed, exclude=False)
            removed = run(control, root / f"removed-{seed}", seed, exclude=True)
            positive = run(signal, root / f"positive-{seed}", seed, exclude=True)
            if retained["split_sha256"] != removed["split_sha256"]:
                raise RuntimeError("retained/removed arms have different memberships")
            print(json.dumps({"seed": seed, "post_outcome_retained": retained,
                              "post_outcome_removed": removed, "signal_control": positive}))


if __name__ == "__main__":
    main()
