"""Installed-package local proposal and separately approved public demo trials."""
import argparse
import hashlib
import json
from pathlib import Path
import tempfile
import numpy as np
from smoke_installed import cli

GOALS=(("digits","Train a handwritten digit classifier on the selected 8x8 digits","digits"),
       ("wine","Classify wine cultivars from their lab measurements","wine"),
       ("mismatch","Translate an English paragraph into Spanish","digits"))


def run(backend,model):
    rows=[]
    with tempfile.TemporaryDirectory(prefix="tp-catalog-smoke-") as temp:
        root=Path(temp)
        for name,goal,dataset in GOALS:
            r=cli(root,"propose-local-catalog","--dataset",dataset,"--goal",goal,
                  "--backend",str(backend),"--model",str(model),"--trust-local-backend",timeout=110)
            assert r["goal_sha256"]==hashlib.sha256(goal.encode()).hexdigest()
            assert r["owner_review_required"] and not r["training_started"] and not r["training_permission"]
            before=set(root.iterdir())
            row=dict(case=name,goal=goal,proposal=r,trials=[])
            # Scripted approval applies ONLY to these invented public demo goals;
            # wrong/missing proposals are never automatically executed.
            if name!="mismatch" and r["state"]=="draft_not_started":
                assert r["plan"]["dataset"]==dataset
                plan=root/(name+"-plan.json")
                plan.write_text(json.dumps(r["plan"]))
                for seed in (17,43,71):
                    reports={}
                    for arm in ("model","random"):
                        path=plan if arm=="model" else root/(name+"-control.json")
                        if arm=="random":path.write_text(json.dumps({"dataset":dataset,"strategy":"random"}))
                        out=root/f"{name}-{arm}-{seed}"
                        report=cli(root,"run","--goal",goal,"--plan",str(path),"--output",str(out),
                                   "--budget","80","--batch-size","20","--seed",str(seed),
                                   "--learners","logistic,extra_trees,rbf_svm",timeout=100)
                        assert report["strategy"]==(r["plan"]["strategy"] if arm=="model" else "random")
                        assert report["existing_answer_use"]["training_records"]==80
                        with np.load(out/"split.npz",allow_pickle=False) as f:
                            arrays={k:f[k].copy() for k in ("acquired","validation","test")}
                        assert not np.intersect1d(arrays["acquired"],arrays["test"]).size
                        assert not np.intersect1d(arrays["validation"],arrays["test"]).size
                        bundle=out/"model.joblib"
                        assert bundle.is_file()
                        reports[arm]=(report,arrays,hashlib.sha256(bundle.read_bytes()).hexdigest())
                    a,b=reports["model"],reports["random"]
                    assert a[0]["data_sha256"]==b[0]["data_sha256"]
                    for k in ("validation","test"):assert np.array_equal(a[1][k],b[1][k])
                    row["trials"].append(dict(seed=seed,training_records=80,validation_records=len(a[1]["validation"]),
                            test_records=len(a[1]["test"]),data_sha256=a[0]["data_sha256"],
                            model_score=a[0]["test"]["balanced_accuracy"],random_score=b[0]["test"]["balanced_accuracy"],
                            model_sha256=a[2],random_sha256=b[2],shared_validation_and_test=True))
            else:
                assert set(root.iterdir())==before
            rows.append(row)
    return dict(scope="scripted approved public offline demos, not real owner assent or independent SOTA evaluation",records=rows)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--backend",type=Path,required=True)
    p.add_argument("--model",type=Path,required=True)
    a=p.parse_args()
    print(json.dumps(run(a.backend.resolve(),a.model.resolve()),ensure_ascii=False,sort_keys=True,separators=(",",":")))
