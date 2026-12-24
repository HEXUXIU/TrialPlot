"""Offline installed-CLI replay of a fictional supplemental measurement project."""
import csv
import json
import math
from pathlib import Path
import shutil
import tempfile

from smoke_installed import cli, require
from smoke_measurements import sha

FIXTURE=Path(__file__).resolve().parents[1]/"examples"/"paper-supplement"


def replay(root):
    fixture=root/"paper"
    shutil.copytree(FIXTURE, fixture)
    original=fixture/"mixed.csv";filled=fixture/"pretend-new-answers.csv"
    new=fixture/"new-samples.csv";later=fixture/"later-review.csv"
    hashes={p:sha(p) for p in (original,filled,new,later)}
    goal="我已经记录了几张纸样的晾干时间，想继续研究"
    idea=cli(root,"draft-intent","--language","zh","--goal",goal,
             "--answer-kind","number","--input-kind","table","--numeric-answers","supplement")
    p=root/"idea.json";p.write_text(json.dumps(idea,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    handoff=cli(root,"prepare-handoff","--intent-draft",p)
    require(handoff["state"]=="idea_review_needed" and not handoff["environment_checked"],"unconfirmed idea checked environment")
    reviewed=cli(root,"prepare-handoff","--intent-draft",p,"--confirmed-intent-sha256",sha(p))
    require(reviewed["next_read_only_check"]=="plan-numeric-supplement" and not reviewed["training_permission"],
            "wrong reviewed handoff")
    plan=cli(root,"plan-numeric-supplement","--csv",original,"--target","drying_minutes",
             "--feature-column","thickness_mm","--feature-column","air_temp_c","--group-column","paper_batch",
             "--seed","17","--use-existing-for-fit","--fit-new-answers","6","--validation-new-answers","4","--review-new-answers","4")
    require(plan["existing_answers_for_fit"]==8 and plan["total_requested_new_answers"]==14 and not plan["training_started"],"unexpected plan")
    q=root/"plan.json";q.write_text(json.dumps(plan,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    common=("--original",original,"--plan",q,"--confirmed-plan-sha256",sha(q))
    worksheet=root/"worksheet"
    exported=cli(root,"export-numeric-supplement-sheet",*common,"--output",worksheet)
    require(exported["requested_new_answers"]==14,"wrong sheet size")
    with (worksheet/"measurements.csv").open(newline="") as f:columns,*blank=csv.reader(f)
    with filled.open(newline="") as f:head,*rows=csv.reader(f)
    require(columns==head and [r[:-1] for r in blank]==[r[:-1] for r in rows] and all(not r[-1] for r in blank),
            "fixture not compatible with reviewed worksheet")
    def sheet(name,start,stop):
        file=root/name
        with file.open("w",newline="") as f:
            w=csv.writer(f);w.writerow(columns)
            w.writerows([*r[:-1],r[-1] if start<=i<stop else ""] for i,r in enumerate(rows))
        return file
    a=sheet("lab-a.csv",0,8);b=sheet("lab-b.csv",6,14)
    partial=root/"partial"
    pr=cli(root,"import-numeric-supplement-sheet",*common,"--sheet",a,"--output",partial)["checked_answers"]
    require(pr["preserved_existing_fit_answers"]==8 and pr["total_recorded_new_answers"]==8 and pr["total_missing_new_answers"]==6,
            "partial answers not accounted correctly")
    denied=root/"denied"
    cli(root,"run-numeric-supplement",*common,"--answered",partial/"answered.csv",
        "--confirmed-answered-sha256",pr["answered_csv_sha256"],"--output",denied,expected_error="still missing")
    require(not denied.exists(),"incomplete answers created a model")
    answers=root/"answers"
    merge=cli(root,"import-numeric-supplement-sheet",*common,"--sheet",a,"--sheet",b,"--output",answers)
    receipt=merge["checked_answers"]
    require(receipt["total_recorded_new_answers"]==14 and receipt["total_missing_new_answers"]==0
            and merge["identical_overlap_records"]==2,"merge lost answers")
    require(receipt==cli(root,"check-numeric-supplement-answers","--original",original,"--plan",q,"--answered",answers/"answered.csv"),
            "full check disagrees with import")
    model=root/"model"
    args=("run-numeric-supplement",*common,"--answered",answers/"answered.csv")
    cli(root,*args,"--confirmed-answered-sha256",pr["answered_csv_sha256"],"--output",denied,
        expected_error="changed")
    require(not denied.exists(),"stale confirmation created a model")
    report=cli(root,*args,"--confirmed-answered-sha256",receipt["answered_csv_sha256"],"--output",model)
    names=("training_labels","previous_training_labels","new_training_labels","validation_labels","review_labels")
    require([report[k] for k in names]==[14,8,6,4,4],"training roles changed")
    trusted=("--bundle",model,"--trust-local-model")
    pred=cli(root,"predict-numeric",*trusted,"--csv",new)["predictions"]
    require(pred==cli(root,"predict-numeric",*trusted,"--csv",new)["predictions"],"reload differs")
    review=cli(root,"check-numeric-model",*trusted,"--pool",original,"--csv",later)
    with later.open(newline="") as f:actual=[float(r["drying_minutes"]) for r in csv.DictReader(f)]
    errs=[abs(a-b) for a,b in zip(actual,pred)]
    require(len(pred)==len(actual)==12 and review["review_records"]==12 and
            math.isclose(sum(errs)/12,review["review"]["mae"],rel_tol=1e-12) and
            math.isclose(max(errs),review["review"]["max_absolute_error"],rel_tol=1e-12),"independent error recount disagrees")
    require(all(sha(p)==h for p,h in hashes.items()),"input changed")
    return {"scope":"fictional paper experiment; scripted choices, no live user or LLM; no scientific result",
            "original_records":plan["candidate_records"],"old_answers":8,"requested_new_answers":14,
            "partial_new_answers":8,"partial_training_refused":True,"stale_confirmation_refused":True,
            "overlap_agreements":2,"fit_selection_review":[14,4,4],
            "selected_model":report["selected_model"],"reserved_review":report["review"],
            "separate_review":review["review"],"predictions":pred,
            "input_hashes":{p.name:h for p,h in hashes.items()},"input_files_unchanged":True,
            "model_file_hashes":{p.name:sha(p) for p in sorted(model.iterdir())},
            "python_socket_audit_denied":True,"local_reload_and_error_recount_match":True}


if __name__=="__main__":
    with tempfile.TemporaryDirectory(prefix="trialplot-supplement-smoke-") as tmp:
        print(json.dumps(replay(Path(tmp)),ensure_ascii=False,indent=2))
