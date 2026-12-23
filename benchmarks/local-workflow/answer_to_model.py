"""Replay an invented labeling project through local CLI, no real user data."""
import csv
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT=Path(__file__).resolve().parents[2]
OFFLINE="""
import runpy,sys
def deny_socket(event,args):
    if event.startswith("socket."):
        raise RuntimeError("Unexpected network access")
sys.addaudithook(deny_socket)
runpy.run_module("agentic_automl",run_name="__main__",alter_sys=True)
"""
HEADER=("length_cm","width_cm","route")


def write(path,rows):
    with path.open("w",newline="",encoding="utf-8") as f:
        w=csv.writer(f)
        w.writerow(HEADER)
        w.writerows(rows)


def fingerprint(path):
    return sha256(path.read_bytes()).hexdigest()


def answer(x,y):
    """Fixed invented routing rule, used only for requested answers and later review."""
    return "oversize" if x+2*y>=60 else "standard"


def run():
    with tempfile.TemporaryDirectory(prefix="trialplot-answer-replay-") as tmp:
        folder=Path(tmp)
        env=dict(os.environ,PYTHONPATH=str(ROOT),OPENBLAS_NUM_THREADS="1",
                 OMP_NUM_THREADS="1",MKL_NUM_THREADS="1")
        def cli(*args):
            p=subprocess.run([sys.executable,"-c",OFFLINE,*map(str,args)],
                             cwd=folder,env=env,capture_output=True,text=True,timeout=90)
            if p.returncode:
                raise RuntimeError(f"{args[0]} failed: {p.stderr}")
            return json.loads(p.stdout)
        source=folder/"candidate.csv"
        review_input=folder/"review-unanswered.csv"
        copy=folder/"manual-answers.csv"
        plan_file=folder/"suggestion.json"
        subset=folder/"checked-answers.csv"
        bundle=folder/"model"
        # Fix both sets of predictors before requesting any answers.
        pool=[(x,y) for x in range(18,42,2) for y in range(10,28,2)]
        later=[(x+.5,y+.5) for x in (19,23,27,31,35,39) for y in (11,15,19,23)]
        assert not set(pool)&set(later)
        write(source,[(x,y,"") for x,y in pool])
        write(review_input,[(x,y,"") for x,y in later])
        original=fingerprint(source)
        frozen_review=fingerprint(review_input)
        features=("--feature-column","length_cm","--feature-column","width_cm")
        sep=cli("check-review-separation","--pool",source,"--review",review_input,*features)
        assert sep["status"]=="no_exact_matches_found"
        plan=cli("plan-labels","--csv",source,"--answer-column","route",*features,
                 "--budget",60,"--method","representative","--seed",17)
        assert plan["training_started"] is False
        plan_file.write_text(json.dumps(plan),encoding="utf-8")
        selected=sorted(row["data_record"] for row in plan["suggested_records"])
        known=set(selected)
        ledger=[]
        rows=[]
        # Only answer the selected records. Do not synthesize labels for
        # unknown pool rows, and do not generate review labels before export.
        for i,(x,y) in enumerate(pool,1):
            if i in known:
                ledger.append(i)
                label=answer(x,y)
            else:
                label=""
            assert len(ledger)<=60
            rows.append((x,y,label))
        assert ledger==selected and len(known)==60
        write(copy,rows)
        flags=("--original",source,"--csv",copy,"--plan",plan_file)
        checked=cli("check-label-answers",*flags)
        assert checked["completed_records"]==selected and not checked["remaining_records"]
        saved=cli("export-label-answers",*flags,"--output",subset)
        assert saved["exported_records"]==60 and saved["training_started"] is False
        assert fingerprint(source)==original
        assert fingerprint(review_input)==frozen_review
        draft=cli("draft-csv","--csv",subset,"--target","route","--goal","Route the fictional parcels",
                  "--budget",32,"--output",bundle)
        assert draft["state"]=="draft_not_started" and not bundle.exists()
        fit=cli(*draft["run_arguments"])
        assert fit["label_budget"]==32 and bundle.is_dir()
        snapshot={p.name:fingerprint(p) for p in bundle.iterdir()}
        assert fingerprint(review_input)==frozen_review
        # The held-aside review file receives its answers only after the
        # model has been saved. This is a scripted control, not OS isolation.
        review=folder/"review-labeled.csv"
        write(review,[(x,y,answer(x,y)) for x,y in later])
        with review.open(newline="",encoding="utf-8") as f:
            read=list(csv.reader(f))[1:]
        assert [(float(x),float(y)) for x,y,_ in read]==later
        checked_review=cli("check-model","--model",bundle/"model.joblib","--csv",review,
                           "--target","route","--trust-local-model","--baseline-label","standard")
        assert snapshot=={p.name:fingerprint(p) for p in bundle.iterdir()}
        assert fingerprint(source)==original and fingerprint(subset)==saved["exported_csv_sha256"]
        counts=checked_review["fixed_baseline_comparison"]
        return {"scope":"invented_local_replay_not_final_benchmark",
                "candidate_rows":len(pool),"candidate_sha256":original,
                "requested_answers":len(selected),"selected_records":selected,
                "exported_rows":saved["exported_records"],"subset_sha256":saved["exported_csv_sha256"],
                "draft_training_budget":draft["training_labels"],"training_labels":fit["label_budget"],
                "internal_validation_rows":draft["validation_examples"],
                "internal_holdback_rows":fit["test"]["size"],
                "unused_acquired_answers":len(selected)-draft["training_labels"]-draft["validation_examples"]-draft["final_test_examples"],
                "total_oracle_answers_including_review":len(ledger)+len(later),
                "internal_holdback_balanced_accuracy":fit["test"]["balanced_accuracy"],
                "review_predictors_sha256":frozen_review,"review_rows":len(later),
                "review_label_generation":"after_model_export","overlap":sep["review_records_matching_pool_measurements"],
                "review_matches":checked_review["matched"],"review_examples":checked_review["examples"],
                "fixed_baseline_counts":{key:counts[key] for key in
                    ("both_matched","model_only_matched","fixed_only_matched","neither_matched","fixed_matched")},
                "bundle_model_sha256":snapshot["model.joblib"],"bundle_files_unchanged":sorted(snapshot)}


if __name__=="__main__":
    print(json.dumps(run(),indent=2))
