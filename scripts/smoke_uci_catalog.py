"""Installed local name searches using an explicitly downloaded UCI catalog."""
import argparse
import hashlib
import json
from pathlib import Path
import tempfile
from smoke_installed import cli

QUERIES=("energy efficiency","electricity","mushroom","raisin","handwriting","building electricity bills","建筑电费","art","diabetes")


def run(catalog):
    manifest=json.loads((catalog/"catalog-manifest.json").read_bytes())
    before={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in catalog.iterdir()}
    records=[]
    with tempfile.TemporaryDirectory(prefix="tp-uci-local-") as td:
        root=Path(td)
        for q in QUERIES:
            result=cli(root,"search-uci-catalog","--catalog",str(catalog),"--query",q,"--limit","10")
            assert result["catalog_sha256"]==manifest["catalog_sha256"]
            assert result["owner_review_required"] and not result["dataset_records_downloaded"]
            assert not result["training_started"] and not list(root.iterdir())
            records.append(dict(query=q,total_matches=result["total_matches"],
                                choices=[[v["id"],v["name"]] for v in result["results"]]))
        assert before=={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in catalog.iterdir()}
    return dict(scope="public UCI metadata-only directory; local exact title word matching, not suitability or license review",
                catalog_sha256=manifest["catalog_sha256"],catalog_entries=manifest["entries"],records=records)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--catalog",type=Path,required=True)
    a=p.parse_args()
    print(json.dumps(run(a.catalog.resolve()),ensure_ascii=False,sort_keys=True,separators=(",",":")))
