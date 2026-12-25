"""Installed public building-energy snapshots and explicit grouped demo trials."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import tempfile
import numpy as np
from smoke_installed import cli


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(source):
    results=[]
    with tempfile.TemporaryDirectory(prefix="tp-energy-public-") as temp:
        root=Path(temp)
        choices=cli(root,"public-data-candidates")["candidates"]
        for c in (v for v in choices if v["source"]=="building-energy"):
            target=c["answer_column"]
            bundle=root/(target+"-data")
            # Explicit scripted public demo source choice. Not a live user's consent.
            prep=cli(root,"prepare-public-data","--source",c["source"],"--target",target,
                     "--confirmed-candidate-sha256",c["candidate_sha256"],"--source-file",str(source),
                     "--output",str(bundle))
            snapshot=cli(root,"check-public-bundle","--bundle",str(bundle))
            assert not prep["training_started"] and not snapshot["training_started"]
            with (bundle/"data.csv").open(newline="") as f:
                rows=list(csv.DictReader(f))
            groups=[r["building_shape"] for r in rows]
            assert len(rows)==768 and len(set(groups))==12
            assert sorted(groups.count(g) for g in set(groups))==[64]*12
            out=root/(target+"-trial")
            draft=cli(root,"draft-public-trial","--bundle",str(bundle),"--goal",
                      "Estimate simulated "+target.replace("_"," ")+" from building parameters",
                      "--budget","80","--output",str(out))
            assert draft["proposal"]["groups_per_partition"]==[8,2,2]
            assert draft["proposal"]["group_column"]=="building_shape"
            assert "building_shape" not in draft["proposal"]["feature_columns"]
            assert not draft["training_started"] and not out.exists()
            f=root/(target+"-draft.json");f.write_text(json.dumps(draft))
            args=("run-public-trial","--bundle",str(bundle),"--draft",str(f),"--confirmed-draft-sha256")
            cli(root,*args,"0"*64,expected_error="draft changed")
            assert not out.exists()
            result=cli(root,*args,sha(f),timeout=120)
            # Direct executor under the exact same prior reviewed settings.
            direct=root/(target+"-direct")
            p=root/(target+"-numeric.json");p.write_text(json.dumps(draft["proposal"]))
            control=cli(root,"run-numeric","--csv",str(bundle/"data.csv"),"--draft",str(p),
                        "--budget","80","--output",str(direct),timeout=120)
            assert result["report"]["review"]==control["review"]
            model_hash=sha(out/"model"/"numeric-model.joblib")
            assert model_hash==sha(direct/"numeric-model.joblib")
            with np.load(out/"model"/"split.npz",allow_pickle=False) as a,np.load(direct/"split.npz",allow_pickle=False) as b:
                assert set(a.files)==set(b.files) and all(np.array_equal(a[k],b[k]) for k in a.files)
                part_groups=[{groups[i] for i in a[k]} for k in ("training_pool","validation","review")]
                assert sum(map(len,part_groups))==len(set.union(*part_groups))==12
                assert set(a["acquired"]).issubset(set(a["training_pool"]))
                sizes=[len(a[k]) for k in ("training_pool","validation","review")]
            results.append(dict(target=target,source_sha256=c["source_sha256"],
                                candidate_sha256=c["candidate_sha256"],csv_sha256=snapshot["csv_sha256"],
                                groups_per_partition=[len(g) for g in part_groups],partition_sizes=sizes,
                                no_base_shape_overlap=True,budget=80,model_sha256=model_hash,
                                selected_model=result["report"]["selected_model"],
                                review=result["report"]["review"],
                                baseline=result["report"]["median_reference_review"],
                                same_model_and_split_as_direct=True,stale_confirmation_refused=True))
    return dict(scope="simulated-building public-source demonstrations, grouped by base shape, not field validation or real owner consent",records=results)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source",type=Path,required=True)
    a=p.parse_args()
    print(json.dumps(run(a.source.resolve()),ensure_ascii=False,sort_keys=True,separators=(",",":")))
