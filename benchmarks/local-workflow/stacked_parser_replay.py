"""Test the two CSV memory prototypes together through a local model export."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from flat_parser_cli import make_digits


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def cli(checkout, env, *args):
    p = subprocess.run([sys.executable, "-m", "agentic_automl", *map(str, args)],
                       cwd=checkout, env=env, capture_output=True, timeout=120)
    if p.returncode != 0 or p.stderr:
        raise ValueError(p.stderr.decode("utf-8", errors="replace"))
    return p.stdout


def make_grouped(path, mixed):
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["x", "style" if mixed else "offset", "batch", "answer"])
        for i in range(64):
            w.writerow([i, ("red,short" if i % 2 else "blue\ntall") if mixed else i % 5,
                        (i // 2) % 8, i % 2])
        w.writerow(["-0.0", "blue\ntall" if mixed else 0, 0, 0])


def fixtures(root):
    for case in ("digits", "numeric_grouped", "mixed_grouped"):
        path, predict = root / f"{case}.csv", root / f"{case}.predict.csv"
        opts, budget = [], 40 if case == "digits" else 20
        if case == "digits":
            make_digits(path)
        else:
            make_grouped(path, case == "mixed_grouped")
            opts += ["--group-column=batch"]
            if case == "mixed_grouped":
                opts += ["--categorical-column=style"]
            else:
                opts += ["--positive-class=1", "--false-negative-cost=2"]
        with path.open(encoding="utf-8", newline="") as source, predict.open(
            "w", encoding="utf-8", newline=""
        ) as destination:
            w = csv.writer(destination, lineterminator="\n")
            columns = (0, 1) if case != "digits" else tuple(range(64))
            for row in csv.reader(source):
                w.writerow([row[i] for i in columns])
        yield case, path, predict, opts, budget


def replay(baseline, combined):
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1",
               MKL_NUM_THREADS="1", PYTHONNOUSERSITE="1", PYTHONHASHSEED="0")
    env.pop("PYTHONPATH", None)
    results = {}
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        for i, (case, path, predict, opts, budget) in enumerate(fixtures(root)):
            # Both builds see the same path and exact reviewed data.
            arms = (("baseline", baseline), ("combined", combined))
            if i % 2:
                arms = arms[::-1]
            artifacts, drafts, outcomes = {}, {}, {}
            for arm, source in arms:
                out = root / f"{case}-{arm}"
                draft = json.loads(cli(source, env, "draft-csv", "--csv", path, "--target=answer",
                                       "--goal=Check the example split", "--output", out,
                                       "--budget", budget, *opts))
                if out.exists() or draft["state"] != "draft_not_started":
                    raise ValueError("draft started work")
                args = draft["run_arguments"]
                draft["run_arguments"] = [x for x in args if not x.startswith("--output=")]
                drafts[arm] = draft
                result = json.loads(cli(source, env, *args))
                saved = json.loads((out / "report.json").read_bytes())
                if saved != result:
                    raise ValueError("saved report differs from stdout")
                del result["seconds"]
                for step in result["rounds"]:
                    del step["seconds"]
                objects = {p.name: p.read_bytes() for p in out.iterdir() if p.name != "report.json"}
                if set(objects) != {"model.joblib", "model-manifest.json", "split.npz"}:
                    raise ValueError("unexpected export contents")
                predictions = cli(source, env, "predict", "--model", out / "model.joblib",
                                  "--csv", predict, "--trust-local-model")
                artifacts[arm] = (objects, predictions)
                outcomes[arm] = result
            for name, records in (("draft", drafts), ("artifacts or predictions", artifacts), ("report", outcomes)):
                if records["baseline"] != records["combined"]:
                    raise ValueError(f"{case}: stack changed the {name}")
            objects, predictions = artifacts["baseline"]
            result = outcomes["baseline"]
            if case != "digits" and result["duplicates_removed"] != 1:
                raise ValueError("expected the signed-zero repeat to be removed")
            results[case] = {
                "input_sha256": digest(path.read_bytes()),
                "artifact_sha256": {k: digest(v) for k, v in sorted(objects.items())},
                "prediction_stdout_sha256": digest(predictions),
                "prediction_rows": len(json.loads(predictions)["predictions"]),
                "training_label_budget": result["label_budget"], "test_rows": result["test"]["size"],
                "duplicates_removed": result["duplicates_removed"],
                "saved_binary_rule": "binary_decision" in result,
                "exact_match_excluding_destination_and_timings": True,
            }
    return results


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("baseline", type=Path)
    p.add_argument("combined", type=Path)
    a = p.parse_args()
    print(json.dumps(replay(a.baseline.resolve(), a.combined.resolve()), indent=2))
