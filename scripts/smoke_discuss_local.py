"""Real local-model discussion walkthrough on invented goals; no training."""
import argparse
import hashlib
import json
from pathlib import Path
import tempfile

from smoke_installed import cli


def run(backend,model):
    cases=[
        ("open","我想研究手工纸的性质，还没想好要模型回答什么。",(), "needs_clarification","answer_kind"),
        ("numeric","根据纸样厚度和温度估计晾干时间，答案是分钟数。",("--answer-kind","number","--input-kind","table"),"needs_clarification","numeric_answers"),
        ("mixed","我想根据纸样的厚度和温度，估计晾干需要多少分钟，已经测过一些样品，但不知道剩下该怎么做。",("--answer-kind","number","--input-kind","table","--numeric-answers","mixed"),"research_only",None),
        ("photo","我想找出每张陶片照片中裂纹的位置，不是给整张一个类别。",("--answer-kind","other","--input-kind","image"),"research_only",None),
        ("audio","想研究录音里的声音类型，还没有决定是整段一个类别还是找出每次声音的位置。",("--answer-kind","category","--input-kind","audio"),"needs_clarification","audio_scope"),
        ("agreed_shape","我想根据表格里的颜色测量值区分三种布料，每行一个类别。",("--answer-kind","category","--input-kind","table"),"route_proposed",None),
        ("paused","先把纸样这个想法留到以后。",("--pause",),"intent_paused",None),
    ]
    rows=[]
    with tempfile.TemporaryDirectory(prefix="tp-discussion-smoke-") as tmp:
        root=Path(tmp)
        for name,goal,flags,state,question in cases:
            d=cli(root,"draft-intent","--goal",goal,"--language","zh",*flags)
            f=root/"idea.json"
            raw=json.dumps(d,ensure_ascii=False).encode()
            f.write_bytes(raw)
            # cli() blocks Python socket operations. The explicit trusted
            # llama executable is a separate process, not an OS sandbox.
            r=cli(root,"discuss-local","--language","zh","--intent-draft",str(f),
                  "--backend",str(backend if name!="paused" else root/"absent"),
                  "--model",str(model if name!="paused" else root/"absent-model"),"--trust-local-backend",
                  timeout=110)
            assert r["intent_sha256"]==hashlib.sha256(raw).hexdigest()
            assert r["state"]==state
            assert (r["question"]["field"] if r["question"] else None)==question
            assert r["owner_review_required"] and not r["training_started"] and not r["training_permission"]
            assert r["model_attempted"]==(name!="paused")
            assert f.read_bytes()==raw and set(root.iterdir())=={f}
            rows.append(dict(case=name,goal=goal,result=r))
    return dict(scope="invented_local_model_discussion_examples_not_real_user_or_quality_study",records=rows)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--backend",type=Path,required=True)
    p.add_argument("--model",type=Path,required=True)
    a=p.parse_args()
    print(json.dumps(run(a.backend.resolve(),a.model.resolve()),ensure_ascii=False,sort_keys=True,separators=(",",":")))
