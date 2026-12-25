"""Development-only title discovery probe, on authored examples and a saved public catalog."""
import argparse
import hashlib
import json
from pathlib import Path
import tempfile
from smoke_installed import cli

# IDs are preselected known leads from the name directory, not suitability labels.
CASES=(
    ("raisin-shape","想用葡萄干的形状测量值区分品种", [850]),
    ("building-simulation","建筑模拟采暖和制冷用量", [242]),
    ("electricity-usage","Measure actual electricity usage over time", [321,290]),
    ("handwriting","识别手写数字", [80,81,178,683]),
    ("mushroom","Identify edible and inedible mushrooms", [73,848]),
    ("concrete","预测混凝土的抗压强度", [165]),
    ("airfoil","想研究翼型风洞噪声", [291]),
    ("wine","Estimate wine quality from laboratory measurements", [186]),
    ("dry-bean","从干豆的形态区分品种", [602]),
    ("appliance","Predict appliances' electricity consumption", [374]),
    ("actual-bills","预测建筑真实电费账单金额", []),
    ("unspecified","我还没有决定要研究什么", []),
)

def run(catalog,backend,model,*,include_partial=False):
    before={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in catalog.iterdir()}
    records=[]
    with tempfile.TemporaryDirectory(prefix="tp-uci-model-") as td:
        root=Path(td)
        for name,goal,leads in CASES:
            # All authored prompts are short enough to try literal name search.
            base=cli(root,"search-uci-catalog","--catalog",str(catalog),"--query",goal,"--limit","5")
            model_result=cli(root,"suggest-uci-search","--catalog",str(catalog),"--goal",goal,
                             "--backend",str(backend),"--model",str(model),"--trust-local-backend","--limit","5",
                             *(["--include-partial"] if include_partial else []),timeout=110)
            assert model_result["goal"]==goal and model_result["owner_review_required"]
            assert not model_result["training_started"] and not model_result["dataset_records_downloaded"]
            assert base["catalog_sha256"]==model_result["catalog_sha256"] and not list(root.iterdir())
            base_ids=[v["id"] for v in base["results"]]
            model_ids=[v["id"] for v in model_result["results"]]
            record=dict(case=name,goal=goal,known_title_leads=leads,literal_ids=base_ids,
                        proposed_queries=model_result["queries"],suggestion_status=model_result["suggestion_status"],
                        proposed_ids=model_ids,total_matches=model_result["total_matches"],
                        literal_hit=bool(set(leads)&set(base_ids)) if leads else None,
                        model_hit=bool(set(leads)&set(model_ids)) if leads else None)
            if include_partial:
                partial=model_result["partial_results"]
                record.update(partial_ids=[x["id"] for x in partial],partial_words=[x["matched_words"] for x in partial],
                              partial_total_matches=model_result["partial_total_matches"],
                              partial_hit=bool(set(leads)&{x["id"] for x in partial}) if leads else None)
            records.append(record)
            print(json.dumps(record,ensure_ascii=False),flush=True)
        assert before=={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in catalog.iterdir()}
    return dict(scope="authored development title-lead retrieval only; no suitability, license, independent evaluation, dataset download or training",
                catalog_sha256=before["catalog.json"],records=records,
                eligible=len([r for r in records if r["known_title_leads"]]),
                literal_hits=sum(r["literal_hit"] is True for r in records),
                model_hits=sum(r["model_hit"] is True for r in records),
                partial_requested=include_partial,
                partial_hits=sum(r.get("partial_hit") is True for r in records) if include_partial else None)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for f in ("catalog","backend","model","output"):
        p.add_argument("--"+f,type=Path,required=True)
    p.add_argument("--include-partial",action="store_true")
    a=p.parse_args()
    receipt=run(a.catalog.resolve(),a.backend.resolve(),a.model.resolve(),include_partial=a.include_partial)
    a.output.write_text(json.dumps(receipt,ensure_ascii=False,sort_keys=True,indent=2)+"\n")
