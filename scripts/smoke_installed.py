"""Exercise the installed TrialPlot package from a fresh directory, with no user data."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

# Runs in each subprocess, after -I removed the checkout and user site from
# import lookup. Blocks Python sockets; this is a regression check, not a sandbox.
OFFLINE = """
import runpy
import sys
def block_socket(event, args):
    if event.startswith("socket."):
        raise RuntimeError("the local TrialPlot example attempted network access")
sys.addaudithook(block_socket)
runpy.run_module("agentic_automl", run_name="__main__", alter_sys=True)
"""
FIXTURE = Path(__file__).resolve().parents[1] / "examples" / "parcel-routing"


def cli(cwd, *flags):
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
    proc = subprocess.run([sys.executable, "-I", "-c", OFFLINE, *flags], cwd=cwd, env=env,
                          capture_output=True, text=True, check=False, timeout=40)
    if proc.returncode:
        raise RuntimeError(f"{flags[0]} exited {proc.returncode}: {proc.stderr.strip()}")
    return json.loads(proc.stdout)


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def main():
    with tempfile.TemporaryDirectory(prefix="trialplot-installed-") as tmp:
        cwd = Path(tmp)
        output = cwd / "installed demo"
        proposed = cli(cwd, "draft-csv", "--csv", str(FIXTURE / "training.csv"),
                       "--goal", "Flag fictional oversized parcels", "--target", "route", "--output", str(output),
                       "--positive-class", "oversize", "--false-negative-cost", "3",
                       "--max-misses", "0", "--max-false-alarms", "2")
        require(proposed["state"] == "draft_not_started" and not output.exists(),
                "draft should not start training or write a bundle")
        final = cli(cwd, *proposed["run_arguments"])
        require(final["label_budget"] == proposed["training_labels"]
                and final["test"]["size"] == proposed["final_test_examples"], "draft/run counts differ")
        policy = final["binary_decision"]["acceptance"]
        require(policy["false_negatives"]["maximum"] == 0 and policy["false_positives"]["maximum"] == 2,
                "run lost the drafted error limits")
        require(all((output / name).is_file() for name in
                    ("report.json", "model.joblib", "model-manifest.json", "split.npz")), "bundle is incomplete")
        trusted = ("--model", str(output / "model.joblib"), "--trust-local-model")
        prediction = cli(cwd, "predict", "--csv", str(FIXTURE / "unlabeled.csv"), *trusted)
        review = cli(cwd, "check-model", "--csv", str(FIXTURE / "review.csv"), "--target", "expected_route", *trusted)
        # Recount independently; don't require any particular accuracy on two examples.
        labels = ["standard", "oversize"]
        predicted = prediction["predictions"]
        require(len(predicted) == len(labels) and set(predicted) <= set(labels), "unexpected predictions")
        require(review["matched"] == sum(p == y for p, y in zip(predicted, labels))
                and review["examples"] == len(labels), "review does not match the exported predictions")
        print(json.dumps({"draft": "not_started", "bundle": "verified", "reviewed_examples": len(labels),
                          "review_matches_prediction_counts": True}))


if __name__ == "__main__":
    main()
