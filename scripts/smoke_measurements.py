"""Replay a fictional measurement-to-model workflow using the installed CLI."""
import csv
import hashlib
import json
import math
from pathlib import Path
import shutil
import tempfile

from smoke_installed import cli, require

FIXTURE = Path(__file__).resolve().parents[1] / "examples" / "paper-drying"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def replay(root):
    fixture = root / "paper"
    shutil.copytree(FIXTURE, fixture)
    candidate = fixture / "candidates.csv"
    filled = fixture / "pretend-measurements.csv"
    new = fixture / "new-samples.csv"
    later = fixture / "later-review.csv"
    originals = {p: sha(p) for p in (candidate, filled, new, later)}
    plan = cli(root, "plan-numeric-measurements", "--csv", candidate,
               "--target", "drying_minutes", "--feature-column", "thickness_mm",
               "--feature-column", "air_temp_c", "--group-column", "paper_batch",
               "--fit-answers", "12", "--validation-answers", "8", "--review-answers", "8",
               "--acquisition", "uniform", "--seed", "17",
               "--max-mean-absolute-error", "2", "--max-absolute-error", "5")
    require(plan["training_started"] is False and plan["total_requested_answers"] == 28,
            "unexpected draft or premature training")
    plan_file = root / "plan.json"
    plan_file.write_text(json.dumps(plan, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    common = ("--candidate", candidate, "--plan", plan_file,
              "--confirmed-plan-sha256", sha(plan_file))
    worksheet = root / "worksheet"
    exported = cli(root, "export-numeric-measurement-sheet", *common, "--output", worksheet)
    require(exported["requested_answers"] == 28 and not exported["training_started"],
            "incorrect sheet export")
    with (worksheet / "measurements.csv").open(newline="") as stream:
        columns, *blank = csv.reader(stream)
    with filled.open(newline="") as stream:
        header, *rows = csv.reader(stream)
    require(header == columns and [r[:-1] for r in rows] == [r[:-1] for r in blank]
            and all(not r[-1] for r in blank), "sample answers differ from the requested worksheet")
    partial = root / "partial.csv"
    omit = {v["record_locations"][0]["data_record"] for v in plan["partitions"].values()}
    with partial.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(columns)
        writer.writerows([*r[:-1], "" if int(r[0]) in omit else r[-1]] for r in rows)
    partial_dir = root / "partial"
    partial_receipt = cli(root, "import-numeric-measurement-sheet", *common,
                          "--sheet", partial, "--output", partial_dir)["checked_answers"]
    require(partial_receipt["total_recorded_answers"] == 25
            and partial_receipt["total_missing_answers"] == 3
            and all(len(v["missing_record_numbers"]) == 1
                    for v in partial_receipt["partitions"].values()), "partial answer counts changed")
    denied = root / "not-trained"
    cli(root, "run-numeric-measurements", *common, "--answered", partial_dir / "answered.csv",
        "--confirmed-answered-sha256", partial_receipt["answered_csv_sha256"], "--output", denied,
        expected_error="some requested answers are still missing")
    require(not denied.exists(), "partial answers created a model folder")
    answer_dir = root / "answers"
    receipt = cli(root, "import-numeric-measurement-sheet", *common, "--sheet", filled,
                  "--output", answer_dir)["checked_answers"]
    require(receipt["total_recorded_answers"] == 28 and receipt["total_missing_answers"] == 0,
            "complete sheet did not import")
    require(receipt == cli(root, "check-numeric-measurement-answers", "--candidate", candidate,
                          "--plan", plan_file, "--answered", answer_dir / "answered.csv"),
            "independent answer check disagrees with import")
    model_dir = root / "model"
    argv = ("run-numeric-measurements", *common, "--answered", answer_dir / "answered.csv",
            "--confirmed-answered-sha256", receipt["answered_csv_sha256"])
    report = cli(root, *argv, "--output", model_dir)
    require([report[k] for k in ("training_labels", "validation_labels", "review_labels")] == [12,8,8],
            "fitting/selection/review budget changed")
    require(set(p.name for p in model_dir.iterdir()) ==
            {"numeric-model.joblib","numeric-manifest.json","split.npz","report.json"}, "incomplete export")
    # Reload in independent CLI processes; later answers are not supplied to fit.
    trusted = ("--bundle", model_dir, "--trust-local-model")
    predictions = cli(root, "predict-numeric", *trusted, "--csv", new)["predictions"]
    require(predictions == cli(root, "predict-numeric", *trusted, "--csv", new)["predictions"],
            "saved model does not repeat")
    reviewed = cli(root, "check-numeric-model", *trusted, "--pool", candidate, "--csv", later)
    with later.open(newline="") as stream:
        actual = [float(r["drying_minutes"]) for r in csv.DictReader(stream)]
    errors = [abs(a-b) for a,b in zip(actual,predictions)]
    require(len(predictions)==len(actual)==12 and reviewed["review_records"]==12
            and math.isclose(sum(errors)/len(errors),reviewed["review"]["mae"],rel_tol=1e-12)
            and math.isclose(max(errors),reviewed["review"]["max_absolute_error"],rel_tol=1e-12),
            "review differs from predictions")
    require(all(sha(p)==h for p,h in originals.items()), "input fixture was changed")
    return {"fixture":"fictional paper drying, not a scientific result",
            "input_hashes":{p.name:h for p,h in originals.items()},
            "candidate_records":plan["candidate_records"],"requested_answers":28,
            "partial_recorded":25,"partial_training_refused":True,
            "fit_selection_review":[12,8,8],"selected_model":report["selected_model"],
            "reserved_review":report["review"],"reserved_limits":report["review_acceptance"],
            "separate_review":reviewed["review"],"separate_limits":reviewed["review_acceptance"],
            "predictions":predictions,"input_files_unchanged":True,
            "reload_matches":True,"later_error_recount_matches":True,
            "python_socket_audit_denied":True}


if __name__=="__main__":
    with tempfile.TemporaryDirectory(prefix="trialplot-measurement-smoke-") as tmp:
        print(json.dumps(replay(Path(tmp)),ensure_ascii=False,indent=2))
