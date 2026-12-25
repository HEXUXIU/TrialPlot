"""Exercise the installed TrialPlot package from a fresh directory, with no user data."""
import argparse
from datetime import datetime, timedelta
import csv
import hashlib
import json
import math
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


def cli(cwd, *flags, expected_error=None, expected_exit=0, timeout=40):
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
    proc = subprocess.run([sys.executable, "-I", "-c", OFFLINE, *flags], cwd=cwd, env=env,
                          capture_output=True, text=True, check=False, timeout=timeout)
    if expected_error is not None:
        require(proc.returncode == 2 and not proc.stdout and expected_error in proc.stderr,
                f"expected a local validation error for {flags[0]}")
        return None
    if proc.returncode != expected_exit:
        raise RuntimeError(f"{flags[0]} exited {proc.returncode}: {proc.stderr.strip()}")
    return json.loads(proc.stdout)


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def smoke_header(cwd):
    path = cwd / "invented.csv"
    original = b'\xef\xbb\xbf"width, cm","notes\rline",answer\r\xffmalformed body'
    path.write_bytes(original)
    args = ("check-csv", "--header-only", "--csv", str(path))
    result = cli(cwd, *args)
    require(result == {"columns": ["width, cm", "notes\rline", "answer"]},
            "header preview decoded more than the header or returned different column names")
    cli(cwd, *args, "--target", "answer", expected_error="--header-only cannot be combined")
    require(path.read_bytes() == original and list(cwd.iterdir()) == [path],
            "header preview wrote or changed a local file")
    path.unlink()


def smoke_answer_summary(cwd):
    """Explicit opt-in is the only place answer names may leave the local table."""
    with tempfile.TemporaryDirectory(prefix="answer-summary-", dir=cwd) as tmp:
        root = Path(tmp)
        path = root / "answers.csv"
        common, rare = "invented-common", "invented-rare"
        source = ("measure,target\n" + "".join(f"{i},{common}\n" for i in range(20))
                  + "".join(f"{i},{rare}\n" for i in range(20, 26))
                  + f"-0.0, {common} \n").encode("utf-8")
        path.write_bytes(source)
        args = ("check-csv", "--csv", str(path), "--target", "target")
        # Default refusal reports counts without names. Check stderr directly,
        # since the generic smoke helper deliberately discards error details.
        proc = subprocess.run([sys.executable, "-I", "-c", OFFLINE, *args],
                              cwd=root, capture_output=True, text=True, timeout=40,
                              env=dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1"))
        require(proc.returncode == 2 and not proc.stdout
                and "At least 2 additional" in proc.stderr
                and common not in proc.stderr and rare not in proc.stderr,
                "ordinary preflight leaked answer names or lost the count refusal")
        report = cli(root, *args, "--answer-summary")
        require(report["answers"] == [
                    {"answer": common, "distinct_inputs": 20,
                     "additional_distinct_inputs_to_minimum": 0},
                    {"answer": rare, "distinct_inputs": 6,
                     "additional_distinct_inputs_to_minimum": 2}]
                and report["records"] == 27 and report["distinct_examples"] == 26
                and report["at_least_two_answer_categories_present"]
                and not report["training_started"]
                and report["csv_snapshot_sha256"] == hashlib.sha256(source).hexdigest()
                and "includes answer names" in report["sharing_note"],
                "named summary changed canonical counts or omitted its sharing warning")
        require(cli(root, *args, "--answer-summary") == report, "summary did not repeat")
        cli(root, *args, "--answer-summary", "--seed", "43", expected_error="does not split data")
        require(path.read_bytes() == source and set(root.iterdir()) == {path},
                "read-only summary changed data or wrote an artifact")


def smoke_first_answers(cwd):
    pool = cwd / "first answers.csv"
    original = (FIXTURE / "first-answers.csv").read_bytes()
    pool.write_bytes(original)
    before = set(cwd.iterdir())
    common = ("plan-labels", "--csv", str(pool), "--answer-column", "route",
              "--feature-column", "length_cm", "--feature-column", "width_cm",
              "--budget", "4")
    for method in ("uniform", "representative"):
        args = (*common, "--method", method)
        plan = cli(cwd, *args)
        rows = plan["suggested_records"]
        require(plan["csv_sha256"] == hashlib.sha256(original).hexdigest()
                and plan["training_started"] is False
                and plan["unanswered_records"] == 12
                and len({r["data_record"] for r in rows}) == 4
                and all(1 <= r["data_record"] <= 12 and
                        r["starting_file_line"] == r["data_record"] + 1 for r in rows),
                "first-answer proposal has wrong source, record positions or count")
        require(cli(cwd, *args) == plan, "same first-answer proposal must repeat")
    require(pool.read_bytes() == original and set(cwd.iterdir()) == before,
            "first-answer planning changed or created a file")
    changed = original.replace(b"12,8,\n", b"12,8,standard\n", 1)
    pool.write_bytes(changed)
    cli(cwd, *common, "--method", "representative", expected_error="answer already present")
    require(pool.read_bytes() == changed and set(cwd.iterdir()) == before,
            "mixed-answer rejection changed or created a file")
    pool.unlink()


def smoke_partial_answers(cwd):
    pool = cwd / "unanswered.csv"
    copy = cwd / "answered copy.csv"
    plan_file = cwd / "local plan.json"
    source = (FIXTURE / "first-answers.csv").read_bytes()
    pool.write_bytes(source)
    args = ("plan-labels", "--csv", str(pool), "--answer-column", "route",
            "--feature-column", "length_cm", "--feature-column", "width_cm",
            "--budget", "4", "--method", "representative")
    plan = cli(cwd, *args)
    plan_bytes = json.dumps(plan, ensure_ascii=False).encode("utf-8")
    plan_file.write_bytes(plan_bytes)
    selected = sorted(row["data_record"] for row in plan["suggested_records"])
    rows = list(csv.reader(source.decode("utf-8").splitlines()))
    marker = "invented-answer-not-in-report"
    for i in selected[:2]:
        rows[i][-1] = marker
    with copy.open("w", encoding="utf-8", newline="") as f:
        csv.writer(f).writerows(rows)
    copy_bytes = copy.read_bytes()
    flags = ("check-label-answers", "--original", str(pool), "--csv", str(copy),
             "--plan", str(plan_file))
    before = {p.name: p.read_bytes() for p in (pool, copy, plan_file)}
    names = set(cwd.iterdir())
    checked = cli(cwd, *flags)
    require(checked["completed_records"] == selected[:2]
            and checked["remaining_records"] == selected[2:]
            and checked["requested_answers"] == 4
            and checked["training_started"] is False
            and checked["original_csv_sha256"] == hashlib.sha256(source).hexdigest()
            and checked["answered_csv_sha256"] == hashlib.sha256(copy_bytes).hexdigest()
            and marker not in json.dumps(checked),
            "partial-answer check did not preserve record positions or privacy")
    require(cli(cwd, *flags) == checked, "same answered copy must repeat")
    require({p.name: p.read_bytes() for p in (pool, copy, plan_file)} == before
            and set(cwd.iterdir()) == names, "partial-answer check wrote a file")

    # Export uses the same verified copy and creates only a new subset.
    subset = cwd / "checked answers.csv"
    export_flags = ("export-label-answers", *flags[1:], "--output", str(subset))
    exported = cli(cwd, *export_flags)
    output_bytes = subset.read_bytes()
    with subset.open(newline="", encoding="utf-8") as f:
        saved = list(csv.reader(f))
    require(saved == [rows[0], *[rows[i] for i in selected[:2]]]
            and exported["exported_records"] == 2
            and exported["exported_csv_sha256"] == hashlib.sha256(output_bytes).hexdigest()
            and exported["training_started"] is False and marker not in json.dumps(exported),
            "export emitted unexpected rows or exposed answers in its report")
    cli(cwd, *export_flags, expected_error="output already exists")
    require(subset.read_bytes() == output_bytes and set(cwd.iterdir()) == names | {subset},
            "repeated export replaced the subset or created an extra artifact")

    # Review against the entire original pool, including an unselected row.
    review = cwd / "future review.csv"
    unused = next(i for i in range(1, len(rows)) if i not in selected)
    review.write_text("width_cm,length_cm,route\n13,19,\n21,36,\n", encoding="utf-8")
    sep = ("check-review-separation", "--pool", str(pool), "--review", str(review),
           "--feature-column", "length_cm", "--feature-column", "width_cm")
    independent = cli(cwd, *sep)
    require(independent["status"] == "no_exact_matches_found"
            and independent["pool_records"] == 12 and independent["review_records"] == 2
            and independent["review_records_matching_pool_measurements"] == 0
            and independent["training_started"] is False,
            "no-match check gave unexpected counts")
    with review.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["width_cm","length_cm","route"])
        x,y,_ = rows[unused]
        writer.writerow([str(float(y)),str(float(x)),marker])
        writer.writerow(["21","36",""])
    review_bytes = review.read_bytes()
    overlap = cli(cwd, *sep, expected_exit=2)
    require(overlap["status"] == "review_overlap_found"
            and overlap["review_records_matching_pool_measurements"] == 1
            and overlap["distinct_shared_measurements"] == 1
            and overlap["training_started"] is False
            and marker not in json.dumps(overlap),
            "the unanswered-pool overlap should be reported without disclosing an answer")
    located = cli(cwd, *sep, "--locate-overlaps", expected_exit=2)
    locations = located.pop("locations")
    require(located == overlap
            and locations["pool"] == [{"record": unused, "line": unused + 1, "reasons": ["shared_measurement"]}]
            and locations["review"] == [{"record": 1, "line": 2, "reasons": ["shared_measurement"]}]
            and marker not in json.dumps(locations),
            "overlap locations changed counts, record positions or privacy")
    require(review.read_bytes() == review_bytes and subset.read_bytes() == output_bytes
            and {p.name: p.read_bytes() for p in (pool, copy, plan_file)} == before
            and set(cwd.iterdir()) == names | {subset, review},
            "review-separation check changed its inputs or created other artifacts")
    subset.unlink()
    review.unlink()

    # A changed measurement is not just another answer.
    changed = copy_bytes.replace(b"12,8,", b"13,8,", 1)
    require(changed != copy_bytes, "fixture measurement change did not apply")
    copy.write_bytes(changed)
    cli(cwd, *flags, expected_error="a non-answer field changed")
    require(copy.read_bytes() == changed, "failed check modified the edited copy")
    unexpected = next(i for i in range(1, len(rows)) if i not in selected)
    rows[unexpected][-1] = marker
    with copy.open("w", encoding="utf-8", newline="") as f:
        csv.writer(f).writerows(rows)
    outside = copy.read_bytes()
    cli(cwd, *flags, expected_error="answer outside the reviewed suggestion")
    require(copy.read_bytes() == outside, "failed check modified the unexpected answer")

    # Source/plan failures take precedence over opening the answered copy.
    copy.unlink()
    pool.write_bytes(source + b"\n")
    cli(cwd, *flags, expected_error="original CSV changed")
    require(pool.read_bytes() == source + b"\n", "failed check modified the changed source")
    pool.write_bytes(source)
    plan["suggested_records"][0]["data_record"] = unexpected
    forged = json.dumps(plan).encode("utf-8")
    plan_file.write_bytes(forged)
    cli(cwd, *flags, expected_error="does not match a fresh local suggestion")
    require(plan_file.read_bytes() == forged, "failed check modified the mismatched plan")
    require(not copy.exists() and set(cwd.iterdir()) == names - {copy},
            "rejected answers created a copy or training output")
    pool.unlink()
    plan_file.unlink()


def smoke_continued_answers(cwd):
    """Resume from the verified full copy, not the smaller exported subset."""
    with tempfile.TemporaryDirectory(prefix="continue-", dir=cwd) as tmp:
        root = Path(tmp)
        original, first, second = (root / name for name in ("original.csv", "first.csv", "second.csv"))
        plan1, plan2, subset = (root / name for name in ("first.json", "second.json", "saved.csv"))
        original.write_bytes((FIXTURE / "first-answers.csv").read_bytes())
        original_bytes = original.read_bytes()
        rows = list(csv.reader(original_bytes.decode("utf-8").splitlines()))

        def propose(source, count, method, *extra):
            return cli(root, "plan-labels", "--csv", str(source), "--answer-column", "route",
                       "--feature-column", "length_cm", "--feature-column", "width_cm",
                       "--budget", str(count), "--method", method, *extra)

        def write_rows(path):
            with path.open("w", newline="", encoding="utf-8") as f:
                csv.writer(f).writerows(rows)

        def check_flags(source, copy, plan):
            return ("check-label-answers", "--original", str(source), "--csv", str(copy),
                    "--plan", str(plan))

        # Two of the four first requests are answered. Exact values, including whitespace,
        # must survive future exports. These are invented labels, not quality evidence.
        a = propose(original, 4, "representative")
        selected = {r["data_record"] for r in a["suggested_records"]}
        require({6, 11} <= selected and a["plan_version"] == 1,
                "initial plan no longer matches the fictional continuation example")
        rows[6][-1], rows[11][-1] = "  invented-old-six  ", "invented-old-eleven"
        write_rows(first)
        plan1.write_text(json.dumps(a), encoding="utf-8")
        first_flags = check_flags(original, first, plan1)
        checked = cli(root, *first_flags)
        require(checked["completed_records"] == [6, 11]
                and set(checked["remaining_records"]) == selected - {6, 11},
                "first batch was not verified")
        first_bytes = first.read_bytes()

        def next_flags(source, copy, plan):
            return ("plan-next-labels", "--original", str(source), "--csv", str(copy),
                    "--plan", str(plan), "--budget", "2", "--method", "marginal-coverage")

        b = cli(root, *next_flags(original, first, plan1))
        require(b == propose(first, 2, "marginal-coverage", "--continue-existing"),
                "verified continuation should preserve the ordinary v2 proposal")
        require(b["plan_version"] == 2 and b["existing_answered_records"] == 2
                and b["unanswered_records"] == 10 and b["requested_answers"] == 2
                and b["csv_sha256"] == hashlib.sha256(first_bytes).hexdigest()
                and [r["data_record"] for r in b["suggested_records"]] == [3, 8]
                and not b["training_started"]
                and "invented-old" not in json.dumps(b),
                "continuation did not keep the first two answers and select only new ones")
        plan2.write_text(json.dumps(b), encoding="utf-8")
        rows[3][-1] = "invented-new-three"
        write_rows(second)
        second_bytes = second.read_bytes()
        flags = check_flags(first, second, plan2)
        export_flags = ("export-label-answers", *flags[1:], "--output", str(subset))
        watched = {p: p.read_bytes() for p in (original, first, plan1, plan2)}

        # No replacement of earlier answers or off-plan additions may reach an export.
        rows[6][-1] = rows[6][-1].strip()
        write_rows(second)
        bad = second.read_bytes()
        cli(root, *export_flags, expected_error="previously provided answer changed")
        cli(root, *next_flags(first, second, plan2), expected_error="previously provided answer changed")
        require(second.read_bytes() == bad and not subset.exists(), "rejected edit wrote output")
        rows[6][-1] = "  invented-old-six  "
        rows[1][-1] = "unreviewed"
        write_rows(second)
        bad = second.read_bytes()
        cli(root, *export_flags, expected_error="outside the reviewed suggestion")
        cli(root, *next_flags(first, second, plan2), expected_error="outside the reviewed suggestion")
        require(second.read_bytes() == bad and not subset.exists(), "unreviewed addition wrote output")

        second.write_bytes(second_bytes)
        checked = cli(root, *flags)
        exported = cli(root, *export_flags)
        require(checked["retained_answered_records"] == 2
                and checked["completed_records"] == [3]
                and checked["remaining_records"] == [8]
                and exported["exported_records"] == 3
                and not checked["training_started"] and not exported["training_started"]
                and "invented-" not in json.dumps([checked, exported]),
                "continuation check/export lost prior/new distinctions or exposed answers")
        with subset.open(newline="", encoding="utf-8") as f:
            saved = list(csv.reader(f))
        require(saved == [["length_cm", "width_cm", "route"],
                          ["15", "9", "invented-new-three"],
                          ["24", "15", "  invented-old-six  "],
                          ["44", "29", "invented-old-eleven"]],
                "saved answers changed values or original order")
        subset_bytes = subset.read_bytes()
        cli(root, *export_flags, expected_error="output already exists")

        # A further proposal starts only on the full checked copy; it never re-asks
        # completed records, and previously verified inputs remain unchanged.
        c = cli(root, *next_flags(first, second, plan2))
        require(c["existing_answered_records"] == 3 and c["unanswered_records"] == 9
                and c["requested_answers"] == 2
                and not {3, 6, 11} & {r["data_record"] for r in c["suggested_records"]},
                "further proposal re-requested a completed answer")
        require(cli(root, *first_flags)["completed_records"] == [6, 11]
                and original.read_bytes() == original_bytes
                and second.read_bytes() == second_bytes
                and subset.read_bytes() == subset_bytes
                and all(p.read_bytes() == data for p, data in watched.items())
                and set(root.iterdir()) == {*watched, second, subset},
                "continuation changed an earlier snapshot or made an unrequested artifact")


def smoke_categorical(cwd):
    art = FIXTURE.parent / "art-materials"
    output = cwd / "art demo"
    draft = cli(cwd, "draft-csv", "--csv", str(art / "training.csv"),
                "--target", "处理方式", "--categorical-column", "材质",
                "--goal", "看看旧材料要不要先整理", "--budget", "12",
                "--output", str(output))
    require(draft["state"] == "draft_not_started" and not output.exists(),
            "categorical draft should not write a bundle")
    cli(cwd, *draft["run_arguments"])
    csv = str(art / "new.csv")
    checked = cli(cwd, "check-bundle", "--bundle", str(output), "--csv", csv)
    require(checked["prediction_input"]["status"] == "matches_recorded_input_schema",
            "bundle did not recognize the categorical input schema")
    model = output / "model.joblib"
    before = model.read_bytes()
    flags = ("predict", "--model", str(model), "--csv", csv, "--trust-local-model")
    normal = cli(cwd, *flags)
    diagnostics = cli(cwd, *flags, "--locate-unseen-categories")
    require(diagnostics.pop("category_check") == {
        "status": "checked", "unseen": [{"column": "材质", "records": [2]}],
    }, "the installed model should flag only the previously unseen category in record 2")
    require(len(normal["predictions"]) == 2 and diagnostics == normal and model.read_bytes() == before,
            "checking unfamiliar categories must preserve answers and model bytes")



def smoke_validation_slots(cwd, previous):
    # A failed second attempt must leave the first verified bundle in place.
    previous_files = {p.name: p.read_bytes() for p in previous.iterdir()}
    common = ("--csv", str(FIXTURE / "training.csv"), "--target", "route",
              "--goal", "Use a limited number of review slots", "--budget", "16",
              "--positive-class", "oversize", "--false-negative-cost", "3")
    zero, blocked = cwd / "zero slots", cwd / "blocked trial"
    draft = cli(cwd, "draft-csv", *common, "--output", str(zero), "--validation-max-flagged", "0")
    require(draft["state"] == "draft_not_started" and not zero.exists(),
            "revision with a review cap must still be a draft")
    report = cli(cwd, *draft["run_arguments"])
    counts = report["binary_decision"]["validation_constraints"]
    require(counts["maximum_flagged"] == counts["predicted_positives"] == 0
            and counts["false_negatives"] == counts["actual_positives"] > 0,
            "zero validation slots must flag nothing, including actual positives")
    require((zero / "model.joblib").is_file(), "feasible zero-slot trial should export")

    draft = cli(cwd, "draft-csv", *common, "--output", str(blocked), "--validation-max-flagged", "3",
                "--validation-max-misses", "0", "--validation-max-false-alarms", "0")
    before = set(cwd.iterdir())
    cli(cwd, *draft["run_arguments"], expected_error="at most 3 total flagged")
    require(not blocked.exists() and set(cwd.iterdir()) == before,
            "infeasible rule left an output directory or staging data")
    require({p.name: p.read_bytes() for p in previous.iterdir()} == previous_files,
            "infeasible rule changed a previous model or report")


def smoke_review_snapshot(cwd, output, expected_review):
    model = output / "model.joblib"
    pool = FIXTURE / "training.csv"
    review = cwd / "checked review.csv"
    review.write_bytes((FIXTURE / "review.csv").read_bytes())
    source = review.read_bytes()
    checked = cli(cwd, "check-review-separation", "--pool", str(pool), "--review", str(review),
                  "--feature-column", "length_cm", "--feature-column", "width_cm")
    require(checked["status"] == "no_exact_matches_found"
            and checked["review_sha256"] == hashlib.sha256(source).hexdigest(),
            "review fixture differs from the checked snapshot")
    digest = checked["review_sha256"]
    args = ("--csv", str(review), "--target", "expected_route")
    single = ("check-model", *args, "--model", str(model), "--trust-local-model")
    paired = ("compare-models", *args, "--first", str(model), "--second", str(model), "--trust-local-models")
    before = {p.name: p.read_bytes() for p in output.iterdir()}
    report = cli(cwd, *single, "--expected-csv-sha256", digest)
    require(report.pop("review_csv_sha256") == digest and report == expected_review,
            "scoring the checked snapshot changed its result")
    report = cli(cwd, *paired, "--expected-csv-sha256", digest)
    require(report.pop("review_csv_sha256") == digest
            and report == cli(cwd, *paired)
            and report["both_matched"] == expected_review["matched"]
            and report["neither_matched"] == expected_review["mismatched"],
            "comparing the checked snapshot changed its result")
    # Even a byte-only change that preserves the parsed CSV must stop scoring.
    review.write_bytes(source + b"\n")
    for command in (single, paired):
        cli(cwd, *command, "--expected-csv-sha256", digest,
            expected_error="changed since you checked")
    require(review.read_bytes() == source + b"\n"
            and {p.name: p.read_bytes() for p in output.iterdir()} == before,
            "failed review modified the new review copy or a saved model")
    review.unlink()


def smoke_numeric(cwd):
    """Exercise the installed numerical workflow, not accuracy on a real domain."""
    import numpy as np

    with tempfile.TemporaryDirectory(prefix="numeric-", dir=cwd) as tmp:
        root = Path(tmp)
        source, draft_path, bundle = (root / name for name in
                                      ("measurements.csv", "draft.json", "numerical model"))
        original = ("x,y,group,unused_answer\n" + "".join(
            f"{i},{3*i+2},{i//5},{1000+i}\n" for i in range(40))).encode()
        source.write_bytes(original)
        args = ("check-numeric-target", "--csv", str(source), "--target", "y",
                "--feature-column", "x", "--group-column", "group",
                "--max-mean-absolute-error", "1000", "--max-absolute-error", "0")
        draft = cli(root, *args)
        require(draft["state"] == "numeric_draft_not_started"
                and set(root.iterdir()) == {source}, "numeric draft wrote a file")
        draft_path.write_text(json.dumps(draft))
        run = ("run-numeric", "--csv", str(source), "--draft", str(draft_path),
               "--budget", "16", "--output", str(bundle))
        source.write_bytes(original.replace(b",1000", b",2000", 1))
        cli(root, *run, expected_error="changed since the numeric draft")
        require(not bundle.exists(), "stale draft started a numerical run")
        source.write_bytes(original)
        report = cli(root, *run)
        require(report["state"] == "numeric_model_exported"
                and report["training_labels"] == 16, "numerical run lost budget")
        saved = {p.name: p.read_bytes() for p in bundle.iterdir()}
        require(set(saved) == {"numeric-model.joblib", "numeric-manifest.json",
                               "report.json", "split.npz"}, "numerical bundle incomplete")
        with np.load(bundle / "split.npz", allow_pickle=False) as split:
            train, val, review = (split[k].tolist() for k in ("acquired", "validation", "review"))
        groups = [set(i//5 for i in indices) for indices in (train, val, review)]
        require(not (groups[0] & groups[1] or groups[0] & groups[2] or groups[1] & groups[2])
                and len(train) == 16 and len(val) == len(review) == 5,
                "numeric split mixed groups or counts")

        fresh = root / "fresh review.csv"
        fresh.write_text("group,y,x\n8,122,40\n9,125,41\n")
        separation = cli(root, "check-review-separation", "--pool", str(source),
                         "--review", str(fresh), "--feature-column", "x", "--group-column", "group")
        require(separation["status"] == "no_exact_matches_found", "fresh review overlaps original")
        check = ("check-numeric-model", "--bundle", str(bundle), "--pool", str(source),
                 "--csv", str(fresh), "--trust-local-model")
        external = cli(root, *check, "--expected-csv-sha256", separation["review_sha256"])
        require(external["state"] == "numeric_model_checked" and external["review_records"] == 2
                and external["sample_groups_checked"] and not external["training_started"]
                and external["review_csv_sha256"] == separation["review_sha256"],
                "fresh numerical review did not check the saved model and snapshot")
        fresh.write_text("group,y,x\n8,122,0\n")
        cli(root, *check, expected_error="review overlaps original table")
        cli(root, *check, "--expected-csv-sha256", separation["review_sha256"],
            expected_error="changed since you checked")
        require(saved == {p.name:p.read_bytes() for p in bundle.iterdir()},
                "fresh review changed the numerical bundle")

        # The model can travel without the training table or split archive.
        portable = root / "portable"
        portable.mkdir()
        for name in ("numeric-model.joblib", "numeric-manifest.json"):
            (portable / name).write_bytes(saved[name])
        source.unlink()
        draft_path.unlink()
        measurements = root / "new measurements.csv"
        measurements.write_text("x\n" + "".join(f"{i}\n" for i in review))
        predict = ("predict-numeric", "--csv", str(measurements), "--bundle", str(portable))
        cli(root, *predict, expected_error="--trust-local-model")
        predictions = cli(root, *predict, "--trust-local-model")["predictions"]
        require(len(predictions) == len(review), "numeric prediction count differs")
        errors = [p-(3*i+2) for p,i in zip(predictions,review)]
        expected = report["review"]
        for key, value in (
            ("mae", math.fsum(abs(e) for e in errors)/len(errors)),
            ("rmse", math.sqrt(math.fsum(e*e for e in errors)/len(errors))),
            ("signed_mean_error", math.fsum(errors)/len(errors)),
            ("max_absolute_error", max(map(abs,errors))),
        ):
            require(math.isclose(expected[key], value, rel_tol=1e-12, abs_tol=1e-12),
                    f"numerical review {key} differs from independent prediction recount")
        checks = report["review_acceptance"]["checks"]
        require(draft["review_limits"] == {"mae":1000., "max_absolute_error":0.}
                and checks == {metric: {"maximum":limit,"observed":expected[metric],
                                        "met":expected[metric]<=limit}
                               for metric,limit in draft["review_limits"].items()}
                and report["review_acceptance"]["all_met"] == all(c["met"] for c in checks.values()),
                "numeric review lost the drafted error limits")
        require([expected[k] for k in ("overestimates","underestimates","exact_matches")]
                == [sum(e>0 for e in errors), sum(e<0 for e in errors), sum(e==0 for e in errors)],
                "numerical review directional counts differ")
        model = portable / "numeric-model.joblib"
        model.write_bytes(model.read_bytes() + b"changed")
        cli(root, *predict, "--trust-local-model", expected_error="saved fingerprint")
        require(saved == {p.name:p.read_bytes() for p in bundle.iterdir()},
                "numeric prediction or rejection modified the original export")
        return {"numerical_draft_run_reload": "verified", "numerical_training_records": len(train),
                "numerical_review_records": len(review), "numerical_group_separation": True,
                "numerical_error_profile_recounted": True, "numerical_tamper_rejected": True,
                "numerical_drafted_error_limits_checked": True,
                "fresh_numerical_review_and_overlap_refusal": True}



def smoke_numeric_repeats(cwd):
    """Check deliberate repeated observations on a fresh installed wheel."""
    import numpy as np

    with tempfile.TemporaryDirectory(prefix="numeric-repeats-", dir=cwd) as tmp:
        root = Path(tmp)
        source = root / "repeated measurements.csv"
        draft_path = root / "draft.json"
        bundle = root / "repeat model"
        rows = [(i, 3*i+2, i//8) for i in range(80)]
        # Two different answers for old vectors, joining groups 0, 1 and 2.
        rows.extend([("-0.0", 42, 1), (8, 46, 2)])
        original = ("x,y,group\n" + "".join(f"{x},{y},{g}\n" for x,y,g in rows)).encode()
        source.write_bytes(original)
        roles = ("--csv", str(source), "--target", "y", "--feature-column", "x")
        audit = cli(root, "check-numeric-repeats", *roles, "--max-absolute-error", "19")
        require(audit["records"] == 82 and audit["distinct_vectors"] == 80
                and audit["repeated_vectors_with_different_answers"] == 2
                and audit["observed_error_lower_bounds"]["max_absolute_error"] == 20.
                and audit["proposed_limit_checks"]["max_absolute_error"]["status"]
                == "impossible_on_observed_records", "repeat audit lost an observed answer or bound")
        located = cli(root, "check-numeric-repeats", *roles, "--max-absolute-error", "19", "--locate")
        locations = located.pop("repeat_locations")
        located.pop("location_note")
        require(located == audit and locations == [
                    {"repeat_group":1, "answers_differ":True, "attains_largest_nonzero_bound":True,
                     "records":[{"record":1,"line":2},{"record":81,"line":82}]},
                    {"repeat_group":2, "answers_differ":True, "attains_largest_nonzero_bound":False,
                     "records":[{"record":9,"line":10},{"record":82,"line":83}]},
                ], "repeat locations did not identify the original observations")
        args = ("check-numeric-target", *roles, "--group-column", "group")
        cli(root, *args, expected_error="repeated measurements need clarification")
        draft = cli(root, *args, "--keep-repeated-measurements")
        require(draft["keep_repeated_measurements"] is True
                and draft["records"] == 82 and draft["distinct_measurement_vectors"] == 80
                and draft["original_group_count"] == 10 and draft["linked_measurement_groups"] == 8
                and not draft["training_started"] and set(root.iterdir()) == {source},
                "repeated measurements were not kept in a read-only draft")
        draft_path.write_text(json.dumps(draft))
        report = cli(root, "run-numeric", "--csv", str(source), "--draft", str(draft_path),
                     "--budget", "24", "--output", str(bundle))
        require(report["training_labels"] == 24 and report["draft"] == draft,
                "repeat run changed the reviewed draft or budget")
        with np.load(bundle/"split.npz", allow_pickle=False) as split:
            parts = [split[k].tolist() for k in ("training_pool", "validation", "review")]
        require(sorted(i for part in parts for i in part) == list(range(82)),
                "repeat run removed or duplicated a recorded observation")
        membership = {i:n for n,part in enumerate(parts) for i in part}
        require(len({membership[i] for i in list(range(24))+[80,81]}) == 1
                and all(membership[i] == membership[j]
                        for i in range(82) for j in range(i)
                        if rows[i][2] == rows[j][2] or float(rows[i][0]) == float(rows[j][0])),
                "repeat run separated linked observations")
        saved = {p.name:p.read_bytes() for p in bundle.iterdir()}
        review = root / "new recorded measurements.csv"
        review.write_text("x,y,group\n100,301,10\n100,305,11\n101,304,10\n")
        checking = ("check-numeric-model", "--bundle", str(bundle), "--pool", str(source),
                    "--csv", str(review), "--trust-local-model")
        cli(root, *checking, expected_error="repeated measurements need clarification")
        checked = cli(root, *checking, "--keep-repeated-measurements")
        require(checked["review_records"] == 3
                and checked["review_distinct_measurement_vectors"] == 2
                and checked["original_kept_repeated_measurements"]
                and checked["review_kept_repeated_measurements"]
                and not checked["training_started"], "review omitted a repeated observation")
        prediction = root / "new inputs.csv"
        prediction.write_text("x\n100\n100\n101\n")
        predicted = cli(root, "predict-numeric", "--csv", str(prediction),
                        "--bundle", str(bundle), "--trust-local-model")["predictions"]
        errors = [p-y for p,y in zip(predicted, (301,305,304))]
        require(len(predicted) == 3 and predicted[0] == predicted[1]
                and math.isclose(checked["review"]["mae"], math.fsum(map(abs,errors))/3,
                                 rel_tol=1e-12), "review did not count all three recorded answers")
        review.write_text("x,y,group\n-0.0,1,10\n0,2,11\n")
        cli(root, *checking, "--keep-repeated-measurements",
            expected_error="2 matching measurements")
        review.write_text("x,y,group\n100,1,0\n100,2,11\n")
        cli(root, *checking, "--keep-repeated-measurements",
            expected_error="1 records in shared sample groups")
        require(source.read_bytes() == original
                and saved == {p.name:p.read_bytes() for p in bundle.iterdir()},
                "repeat review changed the source or fitted bundle")
        return {"repeated_numerical_audit": "verified",
                "repeated_numerical_locations": "verified",
                "repeated_numerical_records_preserved": 82,
                "repeated_numerical_linked_groups": 8,
                "repeated_numerical_review_records": 3,
                "repeated_numerical_cross_table_overlap_refused": True}


def smoke_forecast(cwd):
    """Installed forecast audit, export, portable prediction and later review."""
    import joblib

    with tempfile.TemporaryDirectory(prefix="forecast-", dir=cwd) as tmp:
        root = Path(tmp)
        source, audit_path, bundle = root/"hourly.csv", root/"audit.json", root/"forecast model"
        start = datetime(2026,1,1)
        times = {i:start+timedelta(hours=i) for i in range(80)}
        labels = {i:10+i%24+2*(i//24) for i in times if i!=10}
        stamp = lambda i: times[i].isoformat(timespec="minutes")+"Z"
        def series(indices):
            return ("time,answer\n"+"".join(f"{stamp(i)},{labels[i]}\n" for i in indices)).encode()
        original = series(i for i in range(72) if i in labels)
        source.write_bytes(original)
        args = ("check-forecast-data","--csv",str(source),"--time-column","time",
                "--target","answer","--time-basis","utc","--step-minutes","60",
                "--validation-start",stamp(48),"--review-start",stamp(60),
                "--lag-step","1","--lag-step","24")
        audit = cli(root,*args)
        require(audit["records"]==71 and audit["unrecorded_slots"]==1
                and audit["records_missing_any_lag"]==24 and audit["eligible_records"]==47
                and [audit["partitions"][k]["eligible_records"]
                     for k in ("training_pool","validation","review")]==[23,12,12]
                and not audit["training_started"] and set(root.iterdir())=={source},
                "forecast audit lost an exact historical time or wrote an artifact")
        audit_path.write_text(json.dumps(audit))
        report = cli(root,"run-forecast","--csv",str(source),"--audit",str(audit_path),
                     "--output",str(bundle),"--use-all-eligible-history")
        require(report["audit"]==audit and report["training_records"]==23
                and report["review_records"]==12,
                "forecast run changed reviewed data roles")
        saved = {p.name:p.read_bytes() for p in bundle.iterdir()}
        require(set(saved)=={"forecast-model.joblib","forecast-manifest.json","report.json","split.npz"},
                "forecast export incomplete")
        portable = root/"portable"
        portable.mkdir()
        for name in ("forecast-model.joblib","forecast-manifest.json"):
            (portable/name).write_bytes(saved[name])
        history = root/"past.csv"
        history.write_bytes(series([48,71]))
        first = cli(root,"predict-forecast","--bundle",str(portable),"--at",stamp(72),
                    "--history",str(history),"--trust-local-model")
        # Independently build the fixed calendar and exact historical predictors.
        model = joblib.load(bundle/"forecast-model.joblib")["model"]
        predictors = [[times[i].hour*60+times[i].minute,times[i].weekday(),
                       times[i].month,times[i].day,labels[i-1],labels[i-24]]
                      for i in range(72,80)]
        predictions = model.predict(predictors)
        require(math.isclose(first["prediction"],float(predictions[0]),rel_tol=1e-12),
                "portable forecast differs from independent features")
        later = root/"later.csv"
        later.write_bytes(series(reversed(range(72,80))))
        checking = ("check-forecast-model","--bundle",str(bundle),"--original",str(source),
                    "--csv",str(later),"--trust-local-model")
        checked = cli(root,*checking)
        errors = [float(p)-labels[i] for i,p in zip(range(72,80),predictions)]
        require(checked["review_records"]==8 and checked["missing_lag_counts"]=={"1":0,"24":0}
                and checked["unrecorded_slots_between_audit_end_and_review_end"]==0
                and math.isclose(checked["review"]["mae"],math.fsum(map(abs,errors))/8,rel_tol=1e-12)
                and math.isclose(checked["review"]["rmse"],
                                 math.sqrt(math.fsum(e*e for e in errors)/8),rel_tol=1e-12),
                "later forecast review did not match independent error recount")
        later.write_bytes(series(range(73,80)))
        cli(root,*checking,expected_error="lack an exact past answer")
        later.write_bytes(series(range(71,80)))
        cli(root,*checking,expected_error="after the saved audit")
        later.write_bytes(series(range(72,80)))
        source.write_bytes(original.replace(b",10\n",b",11\n",1))
        cli(root,*checking,expected_error="original CSV or time roles")
        source.write_bytes(original)
        require(saved=={p.name:p.read_bytes() for p in bundle.iterdir()},
                "later review changed the frozen bundle")
        return {"forecast_completion":"verified","forecast_eligible_records":47,
                "forecast_portable_prediction":"verified","later_forecast_review_records":8,
                "forecast_lag_gap_overlap_source_drift_refused":True}


def smoke_text(cwd):
    root=cwd/"text trial";root.mkdir()
    table=root/"texts.csv";audit=root/"audit.json";draft=root/"draft.json";bundle=root/"bundle"
    rows=[(f"{word} category example {source} {i}",label,source)
          for word,label in (("orchard apple","fruit"),("violin piano","instrument"))
          for source,count in (("prep",20),("review",8)) for i in range(count)]
    with table.open("w",newline="") as f:
        csv.writer(f).writerows([("text","answer","source"),*rows])
    saved=table.read_bytes()
    a=cli(root,"check-text-data","--csv",table,"--text-column","text","--target","answer",
          "--text-policy","normalized","--source-column","source","--review-source","review")
    audit.write_text(json.dumps(a))
    d=cli(root,"draft-text","--csv",table,"--audit",audit,"--validation-per-category","4")
    require(d["training_started"] is False and not bundle.exists(),"text draft started training")
    draft.write_text(json.dumps(d))
    final=cli(root,"run-text","--csv",table,"--draft",draft,"--training-per-category","12","--output",bundle)
    require(final["review_records"]==16 and final["training_records"]==24,"text counts differ")
    fresh=[("orchard apple fresh morning","fruit"),("orchard apple fresh night","fruit"),
           ("violin piano fresh morning","instrument"),("violin piano fresh night","instrument")]
    test=root/"new.csv"
    def write(records):
        with test.open("w",newline="") as f:
            csv.writer(f).writerows([("text","answer"),*records])
    write(fresh)
    before={p.name:p.read_bytes() for p in bundle.iterdir()}
    predicted=cli(root,"predict-text","--bundle",bundle,"--csv",test,"--trust-local-model")["predictions"]
    args=("check-text-model","--bundle",bundle,"--original",table,"--csv",test,"--trust-local-model")
    review=cli(root,*args)
    require(review["review"]["correct"]==sum(p==r[1] for p,r in zip(predicted,fresh)) and review["review_records"]==4,
            "text review did not match prediction")
    write([*fresh,(rows[0][0].upper(),rows[0][1])])
    cli(root,*args,expected_error="original")
    require(table.read_bytes()==saved and before=={p.name:p.read_bytes() for p in bundle.iterdir()},
            "text review changed original or bundle")
    return {"text_completion":"verified","text_review_records":4,"text_normalized_overlap_refused":True}


def smoke_image(cwd):
    from PIL import Image
    import random
    root=cwd/"image trial";root.mkdir()
    orig=root/"pictures";orig.mkdir();fresh=root/"new-pictures";fresh.mkdir()
    table=root/"pictures.csv";audit=root/"audit.json";draft=root/"draft.json";bundle=root/"bundle"
    def picture(folder,i,label):
        rng=random.Random(i)
        w,h=(96,64) if i%2 else (64,96)
        pixels=bytearray(rng.randrange(128) for _ in range(w*h*3))
        for j in range(0,len(pixels),3):pixels[j+(label=="green")]+=128
        name=f"{i}.png";Image.frombytes("RGB",(w,h),bytes(pixels)).save(folder/name)
        return name
    rows=[]
    for i,(label,source) in enumerate((label,source) for label in ("red","green")
                 for source,count in (("prep",20),("review",8)) for _ in range(count)):
        rows.append((picture(orig,i,label),label,source))
    with table.open("w",newline="") as f:
        csv.writer(f).writerows([("file","answer","source"),*rows])
    saved=table.read_bytes();inputs={p.name:p.read_bytes() for p in orig.iterdir()}
    a=cli(root,"check-image-data","--csv",table,"--root",orig,"--image-column","file","--target","answer",
          "--source-column","source","--review-source","review")
    audit.write_text(json.dumps(a))
    d=cli(root,"draft-image","--csv",table,"--root",orig,"--audit",audit,"--image-view","original-rgb",
          "--fit-square","64","--feature-view","color-distribution","--validation-per-category","4")
    require(d["training_started"] is False and d["selected_feature_distinctness"]["distinct_retained"]==56
            and not bundle.exists(),"image draft changed data or started training")
    draft.write_text(json.dumps(d))
    r=cli(root,"run-image","--csv",table,"--root",orig,"--draft",draft,"--training-per-category","12","--output",bundle)
    require(r["review_records"]==16 and r["training_records"]==24 and r["selected_recipe"]=="color-distribution_rbf",
            "wrong image fit counts or implicit feature switch")
    test=root/"new.csv"
    records=[(picture(fresh,100+i,label),label) for i,label in enumerate(("red","red","green","green"))]
    def write(records):
        with test.open("w",newline="") as f:
            csv.writer(f).writerows([("file","answer"),*records])
    write(records)
    before={p.name:p.read_bytes() for p in bundle.iterdir()}
    predicted=cli(root,"predict-image","--bundle",bundle,"--csv",test,"--root",fresh,"--trust-local-model")["predictions"]
    args=("check-image-model","--bundle",bundle,"--original",table,"--original-root",orig,"--csv",test,"--root",fresh,"--trust-local-model")
    review=cli(root,*args)
    require(review["review"]["correct"]==sum(p==row[1] for p,row in zip(predicted,records))
            and review["review_records"]==4 and review["selected_feature_distinctness"]["review_distinct_from_original"],
            "image review did not match predictions")
    (fresh/"same.png").write_bytes(inputs[rows[0][0]])
    write([*records,("same.png",rows[0][1])])
    cli(root,*args,expected_error="match decoded pixels")
    require(table.read_bytes()==saved and inputs=={p.name:p.read_bytes() for p in orig.iterdir()}
            and before=={p.name:p.read_bytes() for p in bundle.iterdir()},"image review changed originals or bundle")
    return {"image_completion":"verified","image_review_records":4,"representation_saved":"color-distribution",
            "original_pixel_overlap_refused":True}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--header-only", action="store_true",
                      help="verify the installed preview without exercising the training stack")
    mode.add_argument("--numeric-only", action="store_true",
                      help="verify only the installed numerical prediction workflow")
    mode.add_argument("--forecast-only", action="store_true",
                      help="verify only the installed rolling forecast workflow")
    mode.add_argument("--text-only", action="store_true", help="verify only the installed text workflow")
    mode.add_argument("--image-only", action="store_true", help="verify only the installed image workflow (Pillow required)")
    flags = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="trialplot-installed-") as tmp:
        cwd = Path(tmp)
        if flags.text_only:
            print(json.dumps(smoke_text(cwd)))
            return
        if flags.image_only:
            print(json.dumps(smoke_image(cwd)))
            return
        if flags.forecast_only:
            print(json.dumps(smoke_forecast(cwd)))
            return
        if flags.numeric_only:
            print(json.dumps({**smoke_numeric(cwd), **smoke_numeric_repeats(cwd)}))
            return
        smoke_header(cwd)
        if flags.header_only:
            print(json.dumps({"header_preview": "verified", "body_decoded": False,
                              "incompatible_arguments_rejected": True}))
            return
        smoke_answer_summary(cwd)
        smoke_first_answers(cwd)
        smoke_partial_answers(cwd)
        smoke_continued_answers(cwd)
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
        smoke_review_snapshot(cwd, output, review)
        smoke_categorical(cwd)
        smoke_validation_slots(cwd, output)
        numeric = {**smoke_numeric(cwd), **smoke_numeric_repeats(cwd)}
        print(json.dumps({**numeric, **smoke_forecast(cwd), "draft": "not_started", "bundle": "verified", "reviewed_examples": len(labels),
                          "review_matches_prediction_counts": True,
                          "categorical_install_and_unseen_check": "verified",
                          "answer_summary_explicit_opt_in": "verified",
                          "first_answer_suggestions_read_only": "verified",
                          "partial_answer_check_and_rejections": "verified",
                          "continued_answers_preserved_across_batches": "verified",
                          "answer_subset_export_and_review_separation": "verified",
                          "review_locations_and_checked_snapshot": "verified",
                          "validation_slots_and_previous_bundle": "verified"}))


if __name__ == "__main__":
    main()
