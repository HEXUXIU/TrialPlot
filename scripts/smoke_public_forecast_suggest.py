"""Actual local source-menu probe for the added rolling-series candidate."""
import argparse
import json
from pathlib import Path
import tempfile
from smoke_installed import cli

CASES=(
 ("rolling-en","Predict the next observed hourly bicycle rental count in historical Seoul from earlier observed counts and calendar, with rolling review.",["seoul-bike-hours","rented_bike_count"]),
 ("rolling-zh","用首尔历史每小时实际租车数量与此前已观测的次数，逐小时预测下一时刻，按时间验证。",["seoul-bike-hours","rented_bike_count"]),
 ("latent-demand","Predict unmet rental demand for the next week in a new independent city.",None),
 ("unclear-hour","想预测自行车需求，但还没想好是每小时实际租车数还是缺车时未满足的需求。",None),
 ("old-raisin","Classify measured raisin varieties from seven numerical shape measurements.",["raisin","Class"]),
)

def run(backend,model):
    records=[]
    with tempfile.TemporaryDirectory(prefix="tp-seoul-suggest-") as td:
        root=Path(td)
        for name,goal,expected in CASES:
            r=cli(root,"suggest-public-source","--goal",goal,"--backend",str(backend),"--model",str(model),
                  "--trust-local-backend",timeout=110)
            assert r["owner_review_required"] and not r["downloaded"] and not r["training_started"]
            c=r["candidate"];actual=[c["source"],c["answer_column"]] if c else None
            row=dict(case=name,goal=goal,expected=expected,actual=actual,status=r["status"],matches=actual==expected)
            records.append(row);print(json.dumps(row,ensure_ascii=False),flush=True)
            assert not list(root.iterdir())
    return records

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for f in ("backend","model","output"):p.add_argument("--"+f,type=Path,required=True)
    a=p.parse_args()
    a.output.write_text(json.dumps(run(a.backend.resolve(),a.model.resolve()),ensure_ascii=False,sort_keys=True,indent=2)+"\n")
