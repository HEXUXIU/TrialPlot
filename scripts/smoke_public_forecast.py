"""Installed reviewed public Seoul rental-count rolling forecast, no actual demand claim."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import tempfile
import numpy as np
from smoke_installed import cli

SOURCE="seoul-bike-hours"
TARGET="rented_bike_count"
GOAL="Predict the next observed hourly rental count in the historic Seoul series from calendar and exact earlier observed rental counts; review chronologically."
OTHER="Predict unmet demand for the next week in a new city."

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def run(source):
    with tempfile.TemporaryDirectory(prefix="tp-seoul-public-") as td:
        root=Path(td);bundle=root/"data";out=root/"trial"
        c=next(v for v in cli(root,"public-data-candidates")["candidates"] if v["source"]==SOURCE)
        rargs=("draft-source-review","--source",SOURCE,"--target",TARGET)
        bad=cli(root,*rargs,"--goal",OTHER,"--inputs","no","--answer","no","--evaluation","no")
        assert bad["goal"]==OTHER and bad["state"]=="source_does_not_match"
        p=root/"bad.json";p.write_text(json.dumps(bad))
        cli(root,"prepare-reviewed-public-data","--review",str(p),"--confirmed-review-sha256",sha(p),
            "--source-file",str(root/"missing.zip"),"--output",str(bundle),expected_error="source discussion is unresolved or does not match")
        assert not bundle.exists()
        review=cli(root,*rargs,"--goal",GOAL,"--inputs","yes","--answer","yes","--evaluation","yes")
        assert review["source_candidate"]==c and not review["training_permission"]
        p=root/"review.json";p.write_text(json.dumps(review))
        cli(root,"prepare-reviewed-public-data","--review",str(p),"--confirmed-review-sha256",sha(p),
            "--source-file",str(source),"--output",str(bundle))
        check=cli(root,"check-public-bundle","--bundle",str(bundle))
        assert check["csv_sha256"]==sha(bundle/"data.csv") and not check["training_started"]
        with (bundle/"data.csv").open(newline="") as f:
            data=list(csv.DictReader(f))
        assert len(data)==8760 and data[0]["time_label"]=="2017-12-01T00:00" and data[-1]["time_label"]=="2018-11-30T23:00"
        assert set(data[0])=={"time_label",TARGET}
        zeroes=sum(int(r[TARGET])==0 for r in data);assert zeroes==295
        dargs=("draft-public-forecast","--bundle",str(bundle),"--output",str(out),
               "--validation-start","2018-08-01T00:00","--review-start","2018-10-01T00:00",
               "--lag-step","1","--lag-step","24","--lag-step","168","--use-all-eligible-history","--goal")
        cli(root,*dargs,OTHER,expected_error="research idea differs")
        cli(root,"draft-public-trial","--bundle",str(bundle),"--goal",GOAL,"--budget","80","--output",str(out),
            expected_error="draft-public-forecast")
        draft=cli(root,*dargs,GOAL)
        assert draft["goal"]==GOAL and not draft["training_started"] and not out.exists()
        audit=draft["audit"];assert audit["source_order_descents"]==audit["unrecorded_slots"]==0
        assert audit["unused_column_count"]==0 and audit["time_basis"]=="local-label" and audit["step_minutes"]==60
        q=root/"draft.json";q.write_text(json.dumps(draft))
        fargs=("run-public-forecast","--bundle",str(bundle),"--draft",str(q),"--confirmed-draft-sha256")
        cli(root,*fargs,"0"*64,expected_error="draft changed")
        assert not out.exists()
        result=cli(root,*fargs,sha(q),timeout=120)
        assert (out/"source-review.json").read_bytes()==p.read_bytes()
        assert (out/"public-forecast-draft.json").read_bytes()==q.read_bytes()
        direct=root/"direct";a=root/"audit.json";a.write_text(json.dumps(audit))
        control=cli(root,"run-forecast","--csv",str(bundle/"data.csv"),"--audit",str(a),
                    "--output",str(direct),"--use-all-eligible-history",timeout=120)
        assert control==result["report"]
        model_hash=sha(out/"model"/"forecast-model.joblib")
        assert model_hash==sha(direct/"forecast-model.joblib")
        with np.load(out/"model"/"split.npz",allow_pickle=False) as a,np.load(direct/"split.npz",allow_pickle=False) as b:
            assert set(a.files)==set(b.files) and all(np.array_equal(a[k],b[k]) for k in a.files)
            train,val,review_idx=(a[k] for k in ("training_pool","validation","review"))
            assert max(train)<min(val) and max(val)<min(review_idx)
        forecast=cli(root,"predict-forecast","--bundle",str(out/"model"),"--at","2018-12-01T00:00",
                     "--history",str(bundle/"data.csv"),"--trust-local-model")
        direct_forecast=cli(root,"predict-forecast","--bundle",str(direct),"--at","2018-12-01T00:00",
                          "--history",str(bundle/"data.csv"),"--trust-local-model")
        assert forecast==direct_forecast
        cli(root,"predict-forecast","--bundle",str(out/"model"),"--at","2018-12-01T00:00","--trust-local-model",
            expected_error="supply actual past recorded answers")
        report=result["report"]
        return dict(scope="scripted public historical observed rental-count demonstration; one-step rolling, earlier observations assumed available; no new city or unmet demand claim",
                    source_sha256=c["source_sha256"],candidate_sha256=c["candidate_sha256"],csv_sha256=check["csv_sha256"],
                    source_review_sha256=sha(p),records=8760,zero_count_records=zeroes,chronological_audit=audit,
                    chosen_model=report["selected_model"],model_sha256=model_hash,
                    training_records=report["training_records"],validation_records=report["validation_records"],review_records=report["review_records"],
                    review=report["review"],median_reference=report["median_reference_review"],
                    past_label_references=report["past_label_reference_review"],next_forecast_without_observed_truth=forecast,
                    exact_direct_model_report_split_and_prediction=True,changed_goal_stale_confirmations_and_point_regression_refused=True)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source",type=Path,required=True)
    a=p.parse_args()
    print(json.dumps(run(a.source.resolve()),ensure_ascii=False,sort_keys=True,separators=(",",":")))
