"""Actual local model on new building-energy goals and prior source controls."""
import argparse
import json
from pathlib import Path
import tempfile
from smoke_installed import cli

CASES=[
    ("heating-en","Estimate simulated heating load from eight building parameters: compactness, surfaces, height, orientation and glazing settings.",("building-energy","heating_load")),
    ("cooling-zh","根据建筑体型、朝向、窗的面积和分布等八个设计参数，预测建筑模拟中的制冷负荷。",("building-energy","cooling_load")),
    ("bills-en","Predict actual electricity bills from building surface area and glazing, validated on new independently measured buildings.",None),
    ("ambiguous-zh","想用建筑设计参数预测能耗，但我还没想好要的是制冷还是采暖。",None),
    ("heating-zh","用建筑面积、体型、朝向和玻璃配置的设计参数，估计模拟中的采暖负荷。",("building-energy","heating_load")),
    ("cooling-en","Compare simulated cooling load from numerical building geometry, orientation, and glazing settings, not heating.",("building-energy","cooling_load")),
    ("shape-control","Classify raisin varieties from their measured area, perimeter and other shape features.",("raisin","Class")),
    ("photo-control","Classify raisin varieties directly from raw camera photos.",None),
    ("slump-control","Predict fresh concrete slump in centimeters from seven mix ingredient amounts.",("concrete-slump","SLUMP(cm)")),
    ("unrelated","用鸟叫录音区分鸟类。",None),
]


def run(backend,model):
    records=[]
    with tempfile.TemporaryDirectory(prefix="tp-energy-source-") as tmp:
        root=Path(tmp)
        catalog=cli(root,"public-data-candidates")["candidates"]
        for name,goal,expected in CASES:
            r=cli(root,"suggest-public-source","--goal",goal,"--backend",str(backend),
                  "--model",str(model),"--trust-local-backend",timeout=110)
            assert r["owner_review_required"] and not r["downloaded"]
            assert not r["training_permission"] and not r["training_started"]
            assert not list(root.iterdir())
            if r["candidate"]:
                c=r["candidate"]
                assert c in catalog
                choice=(c["source"],c["answer_column"])
            else:
                choice=None
            correct=(choice==expected and (choice is not None or r["status"]=="model_deferred"))
            records.append(dict(case=name,goal=goal,expected=expected,choice=choice,status=r["status"],correct=correct))
    return dict(scope="invented six-choice source-menu contrasts, not independent user study",records=records,
                correct=sum(r["correct"] for r in records),total=len(records))

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--backend",type=Path,required=True)
    p.add_argument("--model",type=Path,required=True)
    a=p.parse_args()
    print(json.dumps(run(a.backend.resolve(),a.model.resolve()),ensure_ascii=False,sort_keys=True,separators=(",",":")))
