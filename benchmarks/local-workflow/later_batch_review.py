"""Check later fictional batches using an exported model without retraining."""
import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

from batch_shift_probe import make_rows

ROOT = Path(__file__).resolve().parents[2]


def cli(*args):
    run = subprocess.run([sys.executable, "-m", "agentic_automl", *map(str, args)],
                         cwd=ROOT, capture_output=True, text=True, timeout=60)
    if run.returncode:
        raise RuntimeError(run.stderr)
    return json.loads(run.stdout)


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(("measurement", "outcome"))
        writer.writerows(rows)


def run(*, fixed_baseline=False):
    stable = make_rows(False)
    changed = make_rows(True)
    old = [row for (batch, _), row in stable.items() if batch < 4]
    same = [row for (batch, _), row in stable.items() if batch >= 6]
    flipped = [row for (batch, _), row in changed.items() if batch >= 6]
    assert not {x for x, _ in old} & {x for x, _ in same}
    assert [x for x, _ in same] == [x for x, _ in flipped]
    with TemporaryDirectory() as tmp:
        folder = Path(tmp)
        training = folder / "early.csv"
        bundle = folder / "trial"
        write_csv(training, old)
        fit = cli("run", "--csv", training, "--target", "outcome", "--goal", "Check later batches",
                  "--output", bundle, "--budget", 64, "--batch-size", 16, "--learners", "logistic")
        snapshot = {p.name: sha256(p.read_bytes()).hexdigest() for p in bundle.iterdir()}
        # Neither future CSV exists until the original export has committed.
        # The fallback is intentionally selected before writing either table.
        baseline = ("--baseline-label", "0") if fixed_baseline else ()
        results = {}
        for name, rows in (("stable_rule", same), ("reversed_rule", flipped)):
            later = folder / f"{name}.csv"
            write_csv(later, rows)
            review = cli("check-model", "--model", bundle / "model.joblib", "--csv", later,
                         "--target", "outcome", "--trust-local-model", *baseline)
            results[name] = {"matched": review["matched"], "examples": review["examples"]}
            if fixed_baseline:
                paired = review["fixed_baseline_comparison"]
                counts = {k: paired[k] for k in ("both_matched", "model_only_matched",
                                                "fixed_only_matched", "neither_matched", "fixed_matched")}
                # Oracle: labels are balanced and the saved rule's check hits
                # are at one extreme in each fixture.
                expected = (32, 32, 0, 0, 32) if name == "stable_rule" else (0, 0, 32, 32, 32)
                assert tuple(counts.values()) == expected
                results[name]["fixed_answer_comparison"] = counts
            assert snapshot == {p.name: sha256(p.read_bytes()).hexdigest() for p in bundle.iterdir()}
        held = fit["test"]
        return {"early_rows": len(old), "training_labels": fit["label_budget"],
                "early_holdback_examples": held["size"],
                "early_holdback_balanced_accuracy": held["balanced_accuracy"],
                "later_review": results, "bundle_files_unchanged": sorted(snapshot)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixed-baseline", action="store_true",
                        help="also check the preselected constant answer 0")
    print(json.dumps(run(fixed_baseline=parser.parse_args().fixed_baseline), indent=2))
