"""Installed local-model source discussion, explicit scripted choices, and one fit."""
import argparse
import hashlib
import json
from pathlib import Path
import tempfile
import numpy as np
from smoke_installed import cli


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


CASES=(
    ("actual-bills","Predict actual electricity bills from building surface area and glazing, validated on new independently measured buildings.",
     dict(inputs="yes",answer="no",evaluation="no")),
    ("undecided","想用建筑设计参数预测能耗，但我还没想好要的是制冷还是采暖。",
     dict(inputs="yes",answer="unknown",evaluation="unknown")),
    ("simulated-heat","Estimate simulated heating load from eight building parameters: compactness, surfaces, height, orientation and glazing settings.",
     dict(inputs="yes",answer="yes",evaluation="yes")),
)


def run(source,backend,model):
    records=[]
    with tempfile.TemporaryDirectory(prefix="tp-source-review-") as tmp:
        root=Path(tmp)
        for name,goal,decisions in CASES:
            r=cli(root,"suggest-public-source","--goal",goal,"--backend",str(backend),
                  "--model",str(model),"--trust-local-backend",timeout=110)
            candidate=r["candidate"]
            assert not r["training_started"] and not r["downloaded"]
            # A model defer is not replaced with a guessed candidate.
            if not candidate:
                records.append(dict(case=name,goal=goal,model_status=r["status"],result="kept_original_goal_no_candidate"))
                continue
            cargs=("--source",candidate["source"],"--target",candidate["answer_column"],
                   "--language","zh" if name=="undecided" else "en")
            reviewed=cli(root,"draft-source-review","--goal",goal,*cargs)
            assert reviewed["state"]=="source_discussion_open" and reviewed["question"]["field"]=="inputs"
            assert reviewed["goal"]==goal
            # Scripted demo decisions, not inferred from model text or actual user assent.
            # For the positive case, do not consent to a mismatched suggested candidate.
            if name=="simulated-heat" and (candidate["source"],candidate["answer_column"])!=("building-energy","heating_load"):
                decisions=dict(inputs="no",answer="no",evaluation="unknown")
            args=tuple(v for k,d in decisions.items() for v in ("--"+k,d))
            review=cli(root,"draft-source-review","--goal",goal,*cargs,*args)
            assert review["goal"]==goal and not review["training_permission"]
            f=root/(name+"-review.json")
            f.write_text(json.dumps(review,ensure_ascii=False))
            bundle=root/(name+"-data")
            prepare=("prepare-reviewed-public-data","--review",str(f),"--confirmed-review-sha256")
            if review["state"]!="source_review_ready":
                cli(root,*prepare,sha(f),"--source-file",str(root/"does-not-exist"),"--output",str(bundle),
                    expected_error="source discussion is unresolved or does not match")
                assert not bundle.exists()
                records.append(dict(case=name,goal=goal,model_status=r["status"],
                                    candidate=[candidate["source"],candidate["answer_column"]],
                                    review_state=review["state"],question=review["question"],
                                    preparation_refused=True,started=False))
                continue
            cli(root,*prepare,"0"*64,"--source-file",str(source),"--output",str(bundle),
                expected_error="source discussion changed")
            assert not bundle.exists()
            cli(root,*prepare,sha(f),"--source-file",str(source),"--output",str(bundle))
            check=cli(root,"check-public-bundle","--bundle",str(bundle))
            assert check["reviewed_goal_sha256"]==hashlib.sha256(goal.encode()).hexdigest()
            assert (bundle/"source-review.json").read_bytes()==f.read_bytes()
            out=root/"trial"
            draft_args=("draft-public-trial","--bundle",str(bundle),"--budget","80","--output",str(out),"--goal")
            cli(root,*draft_args,"Predict actual electricity bills",expected_error="research idea differs")
            draft=cli(root,*draft_args,goal)
            assert not out.exists() and not draft["training_started"]
            p=root/"trial.json";p.write_text(json.dumps(draft,ensure_ascii=False))
            run_args=("run-public-trial","--bundle",str(bundle),"--draft",str(p),"--confirmed-draft-sha256")
            cli(root,*run_args,"0"*64,expected_error="draft changed")
            assert not out.exists()
            result=cli(root,*run_args,sha(p),timeout=120)
            assert (out/"source-review.json").read_bytes()==f.read_bytes()
            model_sha=sha(out/"model"/"numeric-model.joblib")
            # Same recorded source and settings as a direct native execution.
            # Independent re-run uses the exact numeric draft.
            direct=root/"direct";n=root/"numeric.json";n.write_text(json.dumps(draft["proposal"]))
            control=cli(root,"run-numeric","--csv",str(bundle/"data.csv"),"--draft",str(n),
                        "--budget","80","--output",str(direct),timeout=120)
            assert control["review"]==result["report"]["review"]
            assert model_sha==sha(direct/"numeric-model.joblib")
            with np.load(out/"model"/"split.npz",allow_pickle=False) as a,np.load(direct/"split.npz",allow_pickle=False) as b:
                assert set(a.files)==set(b.files) and all(np.array_equal(a[k],b[k]) for k in a.files)
            records.append(dict(case=name,goal=goal,model_status=r["status"],
                                candidate=[candidate["source"],candidate["answer_column"]],
                                review_state=review["state"],source_review_sha256=sha(f),
                                changed_goal_refused=True,stale_confirmations_refused=True,
                                model_sha256=model_sha,review=result["report"]["review"],
                                direct_equal=True,started=True))
    return dict(scope="actual local-model proposals with separately scripted public-demo choices; not real user approval or semantic verification",
                records=records)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source",type=Path,required=True)
    p.add_argument("--backend",type=Path,required=True)
    p.add_argument("--model",type=Path,required=True)
    a=p.parse_args()
    print(json.dumps(run(a.source.resolve(),a.backend.resolve(),a.model.resolve()),ensure_ascii=False,sort_keys=True,separators=(",",":")))
