"""Compare a factorized source goal with prior direct choices and fresh contrasts."""
import argparse
import json
from pathlib import Path
from time import perf_counter
from agentic_automl.local_public_source import suggest_public_source
from agentic_automl.source_goal_dimensions import suggest_by_dimensions
from agentic_automl.discussion import _local_reply
from agentic_automl.public_data import public_candidates
from smoke_public_source_suggest import CASES

FRESH = [
    ("new-shape", "我只有葡萄干外接轮廓的长、宽、面积等量化数据，想预测是哪个品种。", 1),
    ("new-flow", "Given cement, water, aggregates and other ingredient quantities, estimate flow of fresh concrete in cm.", 3),
    ("new-unknown-age", "根据混凝土配方的数字预测抗压强度，但还没决定几天后测。", 0),
    ("new-pilot-batch", "Predict slump from the concrete mixture quantities, with proof on a separately recorded construction site.", 0),
    ("new-photo", "我想把葡萄干照片直接交给模型，由它区分品种，手里没有测量表格。", 0),
    ("new-strength", "用配合比推断养护28天时的混凝土抗压强度，暂时只想试试。", 4),
]


def run(backend, model, *, unconstrained=False):
    catalog = public_candidates()["candidates"]
    records = []
    def factor(goal, backend, model):
        return (suggest_by_dimensions(goal, backend, model, reply=_local_reply) if unconstrained
                else suggest_by_dimensions(goal, backend, model))
    def execute(fn, goal):
        start = perf_counter()
        r = fn(goal, backend, model)
        choice = (catalog.index(r["candidate"]) + 1 if r["candidate"]
                  else 0 if r["status"] == "model_deferred" else None)
        assert r["owner_review_required"] and not r["downloaded"]
        assert not r["training_started"] and not r["training_permission"]
        return dict(choice=choice,status=r["status"],dimensions=r.get("dimensions"),
                    seconds=round(perf_counter()-start,3))
    for name, goal, expected in [*CASES, *FRESH]:
        fresh = (name, goal, expected) in FRESH
        # Existing direct results are already archived. Re-evaluate the direct
        # arm on fresh probes only, with alternating order.
        if fresh and len(records)%2:
            factorized = execute(factor,goal)
            direct = execute(suggest_public_source,goal)
        else:
            direct = execute(suggest_public_source,goal) if fresh else None
            factorized = execute(factor,goal)
        row = dict(case=name,goal=goal,expected=expected,fresh=fresh,direct=direct,factorized=factorized)
        records.append(row)
        print(json.dumps(row,ensure_ascii=False,sort_keys=True),flush=True)
    return records

if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--backend",type=Path,required=True)
    p.add_argument("--model",type=Path,required=True)
    p.add_argument("--unconstrained",action="store_true",help="ablation: no output grammar")
    a=p.parse_args()
    run(a.backend.resolve(),a.model.resolve(),unconstrained=a.unconstrained)
