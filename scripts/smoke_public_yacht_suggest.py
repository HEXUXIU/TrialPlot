"""Actual local model on sailing-yacht source leads and two old registry controls."""
import argparse
import json
from pathlib import Path
import tempfile
from smoke_installed import cli

CASES=(
    ("related-hulls-en","Estimate measured dimensionless residuary resistance of Delft related sailing-yacht hulls from five hull geometry coefficients and Froude number, evaluating withheld related hull forms.",["yacht-resistance","residuary_resistance_per_displacement"]),
    ("related-hulls-zh","用五项帆船船体几何系数和弗劳德数估算历史试验的无量纲剩余阻力，留出同系列船型验证。",["yacht-resistance","residuary_resistance_per_displacement"]),
    ("new-sea-trial","Predict full sailing resistance in independently measured ocean conditions.",None),
    ("old-raisin","Classify raisin varieties from seven numerical shape measurements.",["raisin","Class"]),
    ("old-energy","Estimate simulated heating load from eight building parameters: compactness, surfaces, height, orientation and glazing settings.",["building-energy","heating_load"]),
)

def run(backend,model):
    records=[]
    with tempfile.TemporaryDirectory(prefix="tp-yacht-suggest-") as td:
        root=Path(td)
        for name,goal,expected in CASES:
            out=cli(root,"suggest-public-source","--goal",goal,"--backend",str(backend),
                    "--model",str(model),"--trust-local-backend",timeout=110)
            assert not out["downloaded"] and not out["training_started"] and out["owner_review_required"]
            assert not out["training_permission"] and not list(root.iterdir())
            c=out["candidate"]
            actual=[c["source"],c["answer_column"]] if c else None
            records.append(dict(case=name,goal=goal,expected=expected,actual=actual,status=out["status"],matches=actual==expected))
    return records

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--backend",type=Path,required=True)
    p.add_argument("--model",type=Path,required=True)
    a=p.parse_args()
    print(json.dumps(run(a.backend.resolve(),a.model.resolve()),ensure_ascii=False,sort_keys=True,separators=(",",":")))
