"""Replay real pinned public sources offline using an installed package."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import tempfile
from smoke_installed import cli


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(raisin,slump):
    records=[]
    with tempfile.TemporaryDirectory(prefix="trialplot-public-data-") as tmp:
        root=Path(tmp)
        listed=cli(root,"public-data-candidates")
        assert not listed["downloaded"] and not listed["training_started"] and not list(root.iterdir())
        for i,item in enumerate(c for c in listed["candidates"] if c["source"] in ("raisin","concrete-slump")):
            source=item["source"];target=item["answer_column"];features=item["input_columns"]
            raw=raisin if source=="raisin" else slump
            paths=[root/f"source-{i}-{suffix}" for suffix in ("a","b")]
            receipts=[]
            for out in paths:
                r=cli(root,"prepare-public-data","--source",source,"--target",target,
                      "--confirmed-candidate-sha256",item["candidate_sha256"],"--source-file",str(raw),
                      "--output",str(out))
                assert not r["training_started"] and r["owner_review_required"]
                assert r["candidate"]==item and r["acquisition"]=="verified_local_snapshot"
                assert set(p.name for p in out.iterdir())=={"data.csv","source-manifest.json"}
                assert r["csv_sha256"]==digest(out/"data.csv")
                receipts.append(r)
            assert receipts[0]==receipts[1]
            path=paths[0]/"data.csv"
            assert path.read_bytes()==(paths[1]/"data.csv").read_bytes()
            with path.open(newline="") as f:
                header,*rows=csv.reader(f)
            assert header==[*features,target] and len(rows)==item["rows"]
            assert not set(item["excluded_columns"])&set(header)
            assert digest(raw)==item["source_sha256"]
            record=dict(source=source,target=target,receipt=receipts[0],repeated_bytes=True)
            if source=="raisin":
                audit=cli(root,"check-csv","--csv",str(path),"--target",target)
                record["preflight"]={"rows":audit["rows"],"training_pool":audit["training_pool"],
                                     "validation_rows":audit["validation_rows"],"test_rows":audit["test_rows"]}
                # Scripted approval solely for this public demo, not inferred from acquisition.
                out=root/"raisin-model"
                report=cli(root,"run","--goal","Classify raisin varieties from measured shape","--csv",str(path),
                           "--target",target,"--budget","80","--batch-size","20","--seed","17",
                           "--learners","logistic,extra_trees,rbf_svm","--output",str(out),timeout=100)
                record["demo_trial"]={"training_records":report["existing_answer_use"]["training_records"],
                                      "balanced_accuracy":report["test"]["balanced_accuracy"],
                                      "baseline":report["held_out_baseline"],"model_sha256":digest(out/"model.joblib")}
            else:
                args=("check-numeric-target","--csv",str(path),"--target",target)
                for f in features:args+=("--feature-column",f)
                audit=cli(root,*args)
                record["preflight"]=audit
                # Only the explicitly selected slump outcome is fitted in this demo.
                if target=="SLUMP(cm)":
                    draft=root/"slump-draft.json";draft.write_text(json.dumps(audit))
                    out=root/"slump-model"
                    report=cli(root,"run-numeric","--csv",str(path),"--draft",str(draft),
                               "--budget","40","--output",str(out),timeout=100)
                    record["demo_trial"]={"training_records":report["training_labels"],
                                          "model":report["selected_model"],"review":report["review"],
                                          "model_sha256":digest(out/"numeric-model.joblib")}
            records.append(record)
    return dict(scope="real public snapshot replay and separately scripted demo approvals; not a new field study",records=records)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raisin",type=Path,required=True)
    p.add_argument("--slump",type=Path,required=True)
    a=p.parse_args()
    print(json.dumps(run(a.raisin.resolve(),a.slump.resolve()),ensure_ascii=False,sort_keys=True,separators=(",",":")))
