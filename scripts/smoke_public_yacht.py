"""Installed sailing-yacht source review and grouped demonstration; no engineering validation."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import tempfile
import numpy as np
from smoke_installed import cli

GOAL="Compare measured dimensionless residuary resistance of related Delft sailing-yacht hulls using geometry and Froude number; review on held-out related hull forms."
TARGET="residuary_resistance_per_displacement"
SOURCE="yacht-resistance"

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def run(source):
    with tempfile.TemporaryDirectory(prefix="tp-yacht-public-") as temp:
        root=Path(temp)
        c=next(v for v in cli(root,"public-data-candidates")["candidates"] if v["source"]==SOURCE)
        base=("draft-source-review","--source",SOURCE,"--target",TARGET)
        # A different research idea requires its own review and cannot be silently substituted.
        other="Predict full sailing resistance in independently measured ocean conditions."
        bad=cli(root,*base,"--goal",other,"--inputs","yes","--answer","no","--evaluation","no")
        assert bad["state"]=="source_does_not_match" and bad["goal"]==other
        f=root/"bad.json";f.write_text(json.dumps(bad))
        bundle=root/"data"
        cli(root,"prepare-reviewed-public-data","--review",str(f),"--confirmed-review-sha256",sha(f),
            "--source-file",str(root/"missing.zip"),"--output",str(bundle),expected_error="source discussion is unresolved or does not match")
        assert not bundle.exists()
        # Scripted choices for public demonstration, not a live user's approval.
        review=cli(root,*base,"--goal",GOAL,"--inputs","yes","--answer","yes","--evaluation","yes")
        assert review["source_candidate"]==c and not review["training_permission"]
        f=root/"review.json";f.write_text(json.dumps(review))
        args=("prepare-reviewed-public-data","--review",str(f),"--confirmed-review-sha256")
        cli(root,*args,"0"*64,"--source-file",str(source),"--output",str(bundle),expected_error="source discussion changed")
        assert not bundle.exists()
        prep=cli(root,*args,sha(f),"--source-file",str(source),"--output",str(bundle))
        snapshot=cli(root,"check-public-bundle","--bundle",str(bundle))
        assert not prep["training_started"] and not snapshot["training_started"]
        with (bundle/"data.csv").open(newline="") as file:
            rows=list(csv.DictReader(file))
        groups=[r["hull_form"] for r in rows]
        assert len(rows)==308 and len(set(groups))==22
        assert sorted(groups.count(g) for g in set(groups))==[14]*22
        assert len({tuple(r[f] for f in c["input_columns"]) for r in rows})==308
        out=root/"trial"
        draft_args=("draft-public-trial","--bundle",str(bundle),"--budget","48","--output",str(out),"--goal")
        cli(root,*draft_args,other,expected_error="research idea differs")
        draft=cli(root,*draft_args,GOAL)
        assert draft["proposal"]["group_column"]=="hull_form"
        assert "hull_form" not in draft["proposal"]["feature_columns"]
        assert not draft["training_started"] and not out.exists()
        p=root/"draft.json";p.write_text(json.dumps(draft))
        args=("run-public-trial","--bundle",str(bundle),"--draft",str(p),"--confirmed-draft-sha256")
        cli(root,*args,"0"*64,expected_error="draft changed")
        assert not out.exists()
        result=cli(root,*args,sha(p),timeout=120)
        assert (out/"source-review.json").read_bytes()==f.read_bytes()
        # The same numeric executor, same data and exact split, outside the public workflow.
        direct=root/"direct";n=root/"numeric.json";n.write_text(json.dumps(draft["proposal"]))
        control=cli(root,"run-numeric","--csv",str(bundle/"data.csv"),"--draft",str(n),
                    "--budget","48","--output",str(direct),timeout=120)
        assert result["report"]["review"]==control["review"]
        model_hash=sha(out/"model"/"numeric-model.joblib")
        assert model_hash==sha(direct/"numeric-model.joblib")
        with np.load(out/"model"/"split.npz",allow_pickle=False) as a,np.load(direct/"split.npz",allow_pickle=False) as b:
            assert set(a.files)==set(b.files) and all(np.array_equal(a[k],b[k]) for k in a.files)
            part_groups=[{groups[i] for i in a[k]} for k in ("training_pool","validation","review")]
            assert sum(map(len,part_groups))==len(set.union(*part_groups))==22
            assert set(a["acquired"]).issubset(set(a["training_pool"]))
            sizes=[len(a[k]) for k in ("training_pool","validation","review")]
        return dict(scope="public historical sailing-yacht demo, 22 related hull forms; no independent hull family, sea-trial or design validation",
                    target=TARGET,source_sha256=c["source_sha256"],candidate_sha256=c["candidate_sha256"],
                    csv_sha256=snapshot["csv_sha256"],source_review_sha256=sha(f),
                    groups_per_partition=[len(g) for g in part_groups],partition_sizes=sizes,
                    no_hull_form_overlap=True,budget=48,model_sha256=model_hash,
                    selected_model=result["report"]["selected_model"],review=result["report"]["review"],
                    baseline=result["report"]["median_reference_review"],
                    same_model_and_split_as_direct=True,stale_confirmations_refused=True,
                    unsuitable_sea_goal_and_changed_goal_refused=True)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source",type=Path,required=True)
    a=p.parse_args()
    print(json.dumps(run(a.source.resolve()),ensure_ascii=False,sort_keys=True,separators=(",",":")))
