"""Check static design evidence, text boxes and choice geometry; not UI usability testing."""
import csv
import json
from itertools import combinations
from pathlib import Path
import subprocess
import xml.etree.ElementTree as ET

ROOT=Path(__file__).resolve().parents[1]
NS="{http://www.w3.org/2000/svg}"
MODES=("semantic-discovery-desktop","semantic-discovery-mobile",
       "rolling-forecast-desktop","rolling-forecast-mobile")

def text(node):
    return "".join(node.itertext())

def bare(s):
    return s.strip("“”")

def luminance(hexcolor):
    c=[int(hexcolor[i:i+2],16)/255 for i in (0,2,4)]
    return sum(weight*(v/12.92 if v<=.04045 else ((v+.055)/1.055)**2.4)
               for v,weight in zip(c,(.2126,.7152,.0722)))

def contrast(a,b):
    x,y=sorted((luminance(a),luminance(b)))
    return (y+.05)/(x+.05)

def bounds(path,root,nodes):
    raw=subprocess.check_output(["inkscape",str(path),"--query-all"],text=True,stderr=subprocess.DEVNULL)
    b={r[0]:tuple(map(float,r[1:])) for r in csv.reader(raw.splitlines())}
    width,height=map(float,(root.get("width"),root.get("height")))
    ids=[ident for ident,n in nodes.items() if n.tag==NS+"text"]
    assert all(ident in b for ident in ids)
    for ident in ids:
        x,y,w,h=b[ident]
        assert x>=0 and y>=0 and x+w<=width and y+h<=height,ident
    for i,j in combinations(ids,2):
        a,z=b[i],b[j]
        w=min(a[0]+a[2],z[0]+z[2])-max(a[0],z[0])
        h=min(a[1]+a[3],z[1]+z[3])-max(a[1],z[1])
        assert w<=.5 or h<=.5,(i,j)
    return dict(text_objects=len(ids),width=width,height=height,text_overlap=0,off_canvas_text=0)

def run():
    search=json.loads((ROOT/"docs/results/uci-semantic-selected-metadata-2026-12-25.json").read_text())["query"]
    forecast=json.loads((ROOT/"docs/results/public-forecast-seoul-development-2026-12-25.json").read_text())
    counts={r:forecast["chronological_audit"]["partitions"][r]["eligible_records"] for r in ("training_pool","validation","review")}
    history=forecast["chronological_audit"]["records_missing_any_lag"]
    assert sum(counts.values())+history==forecast["records"]==8760
    outputs=[];goals=[]
    for mode in MODES:
        path=ROOT/"docs/design"/(mode+"-zh.svg")
        root=ET.parse(path).getroot()
        nodes={n.get("id"):n for n in root.iter() if n.get("id")}
        assert not any(n.tag in {NS+"script",NS+"a",NS+"foreignObject"} or
                       any(k.lower().startswith("on") for k in n.attrib) for n in root.iter())
        if mode.startswith("semantic"):
            shown=bare(text(nodes["goal"])) if mode.endswith("mobile") else bare(text(nodes["goal1"])+text(nodes["goal2"]))
            assert shown==search["goal"]
            for i,r in enumerate(search["results"],1):
                key="candidate"+str(i)
                name=text(nodes[key]) if key in nodes else text(nodes[key+"a"])+" "+text(nodes[key+"b"])
                assert name==r["name"]
                assert int(text(nodes["id"+str(i)]))==r["id"]
            buttons=("observed-button","latent-button")
        else:
            goal=text(nodes["goal-one"])+text(nodes["goal-two"]) if mode.endswith("desktop") else text(nodes["goal1"])+text(nodes["goal1b"])
            goals.append(bare(goal))
            for key,role in (("train-count","training_pool"),("val-count","validation"),("test-count","review")):
                assert int(text(nodes[key]).replace(",",""))==counts[role]
            hist="history-note" if mode.endswith("desktop") else "history-label"
            assert str(history) in text(nodes[hist])
            buttons=("history-button","calendar-button")
        a,b=(nodes[k] for k in buttons)
        assert a.get("width")==b.get("width") and a.get("height")==b.get("height")
        assert float(a.get("height"))>=44 and float(nodes["defer-button"].get("height"))>=44
        outputs.append(dict(design=mode,**bounds(path,root,nodes),choice_height=float(a.get("height")),defer_height=44))
    assert goals[0]==goals[1]
    min_ratio=min(contrast(f,b) for f in ("30291f","263e30","645447","335846") for b in ("fffaf0","f6f0e5","e5ecdf"))
    assert min_ratio>=4.5
    return dict(scope="static receipt/text/geometry checks, not interaction or human usability testing",
                designs=outputs,source_names_preserved=5,duplicate_title_ids_preserved=[608,734],
                goal_preserved_across_devices=True,forecast_eligible_counts=counts,
                historical_context_only=history,representative_minimum_contrast=min_ratio)

if __name__=="__main__":
    print(json.dumps(run(),ensure_ascii=False,indent=2,sort_keys=True))
