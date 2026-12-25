"""Verified public source -> reviewed draft -> explicit demo fit, against direct execution."""
import argparse
import hashlib
import json
from pathlib import Path
import tempfile
import numpy as np
from smoke_installed import cli


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def run(raisin,slump):
    rows=[]
    with tempfile.TemporaryDirectory(prefix="tp-public-trial-") as temp:
        root=Path(temp)
        choices=cli(root,"public-data-candidates")["candidates"]
        for source,target,raw,budget,goal in (
            ("raisin","Class",raisin,80,"Classify measured raisin varieties"),
            ("concrete-slump","SLUMP(cm)",slump,40,"Estimate slump cm from measured mixture ingredients")):
            item=next(c for c in choices if c["source"]==source and c["answer_column"]==target)
            bundle=root/f"{source}-data";out=root/f"{source}-trial";direct=root/f"{source}-direct"
            cli(root,"prepare-public-data","--source",source,"--target",target,"--confirmed-candidate-sha256",
                item["candidate_sha256"],"--source-file",str(raw),"--output",str(bundle))
            checked=cli(root,"check-public-bundle","--bundle",str(bundle))
            draft=cli(root,"draft-public-trial","--bundle",str(bundle),"--goal",goal,"--budget",str(budget),"--output",str(out))
            assert draft["source_check"]==checked and not draft["training_started"] and not out.exists()
            f=root/f"{source}-draft.json"
            f.write_text(json.dumps(draft,ensure_ascii=False))
            args=("run-public-trial","--bundle",str(bundle),"--draft",str(f),"--confirmed-draft-sha256")
            cli(root,*args,"0"*64,expected_error="draft changed")
            assert not out.exists()
            # Scripted consent for these two public demos only.
            result=cli(root,*args,sha(f),timeout=120)
            assert (out/"public-trial-draft.json").read_bytes()==f.read_bytes()
            assert result["model_report_sha256"]==sha(out/"model"/"report.json")
            if source=="raisin":
                p=draft["proposal"]
                direct_args=[f"--output={direct}" if v.startswith("--output=") else v for v in p["run_arguments"]]
                control=cli(root,*direct_args,timeout=120)
                score=result["report"]["test"];expected=control["test"]
                model="model.joblib"
            else:
                p=root/"numeric-direct.json";p.write_text(json.dumps(draft["proposal"]))
                control=cli(root,"run-numeric","--csv",str(bundle/"data.csv"),"--draft",str(p),
                            "--budget",str(budget),"--output",str(direct),timeout=120)
                score=result["report"]["review"];expected=control["review"]
                model="numeric-model.joblib"
            assert score==expected
            model_hash=sha(out/"model"/model)
            assert model_hash==sha(direct/model)
            with np.load(out/"model"/"split.npz",allow_pickle=False) as a,np.load(direct/"split.npz",allow_pickle=False) as b:
                assert set(a.files)==set(b.files)
                assert all(np.array_equal(a[k],b[k]) for k in a.files)
            rows.append(dict(source=source,target=target,goal=goal,budget=budget,source_sha256=checked["csv_sha256"],
                             candidate_sha256=item["candidate_sha256"],model_sha256=model_hash,
                             score=score,direct_score=expected,identical_model_and_split=True,
                             stale_confirmation_refused=True))
    return dict(scope="scripted public-source demonstration, not real owner approval or independent SOTA",records=rows)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raisin",type=Path,required=True)
    p.add_argument("--slump",type=Path,required=True)
    a=p.parse_args()
    print(json.dumps(run(a.raisin.resolve(),a.slump.resolve()),ensure_ascii=False,sort_keys=True,separators=(",",":")))
