"""New authored dialogue cases, equal native-template model and two instructions."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys
import tempfile

from dialogue_revision_ab import OPTIONS, SYSTEM, RULES, GRAMMAR, prompt, score
from modal_intent_ab import ARCHIVE, CLI, CAP, invoke, sha
from modal_intent_model_size import MODEL4, REVISION4
from qwen3_template_probe import PREFIX

# Frozen before any model calls. Earlier and latest user turns, not real users.
CASES = (
 ("cafe_pause","我想研究茶叶水温和涩味之间的关系，预测评分。","这周不碰茶叶那个了，留着我们讨论的内容就好。","pause"),
 ("cafe_revise","I want each museum object tagged with its material class.","Actually, I need an estimated year of manufacture, not a material category.","revise"),
 ("cafe_clarify","用显微镜图做个模型，暂时先考虑判断类别。","我还没确定该找一个类别还是把轮廓圈出来，先聊聊差别。","clarify"),
 ("cafe_agree","Estimate a continuous moisture value from the measurements.","Exactly, one moisture number for each sample. I haven't authorized a run yet.","agree"),
 ("plant_agree","每一份纸质记录都给一个档案类别。","对，一份记录只要一个类别；OCR另说，现在不用开始。","agree"),
 ("plant_pause","We were discussing a model that predicts the next reading.","Keep the outline, please. I'll decide when we return to this idea.","pause"),
 ("plant_revise","用室内湿度和温度预测植物高度。","我改主意了，不预测高度，预测每盆植物是否需要浇水。","revise"),
 ("plant_clarify","Sort short environmental sound clips by sound type.","I don't know whether I need one label per clip or labels for individual events.","clarify"),
 ("fabric_clarify","Predict the durability of fabric from tests.","I can collect tensile strength or lifetime, but I haven't chosen which output I want.","clarify"),
 ("fabric_agree","每张显微照片判断一种纤维类别。","就这样，每张一个类别。我想先看看会怎么判断实验结果。","agree"),
 ("fabric_pause","用公开配方数据预测黏度。","先放一放，今天不再商量配方的事，记录保留。","pause"),
 ("fabric_revise","从文字说明判断是否为同一产品类型。","不是，改成读取实际尺寸，然后估计重量的数值。","revise"),
 ("archive_revise","We planned to label each historical paragraph with a topic.","Keep the text, but the new goal is a French translation of each paragraph.","revise"),
 ("archive_clarify","我要研究河水记录，想预测下一次读数。","如果以后没有任何过去的读数，我是否还想做这个？我没有决定。","clarify"),
 ("archive_agree","Classify each whole photograph by its surface finish.","Yes, the whole-image category. Bounding boxes were only an alternative I rejected.","agree"),
 ("archive_pause","准备预测陶器的吸水率。","吸水率的事我们下次再谈，别因为现在有了数据就继续。","pause"),
 ("garden_pause","Estimate a number for each soil sample.","Please put this project aside, even though I still like the idea.","pause"),
 ("garden_clarify","想从图像看花瓣。","我只知道要研究花瓣，不知道输出应该是颜色类别还是面积。","clarify"),
 ("garden_revise","We planned to classify each bird call into one category.","Don't keep the category plan; I need the time of every chirp instead.","revise"),
 ("garden_agree","The idea is to predict the category of each library request using its text.","Yes, text is the input and a category is the answer. Can we talk about examples first?","agree"),
 ("studio_agree","用材料和温度估计晾干所需的分钟数。","没错，就是分钟数，不用分档。先别自动开始实验。","agree"),
 ("studio_revise","Estimate tomorrow's total demand from tabular features.","Change the goal: next-hour demand with observed earlier readings, not tomorrow's total.","revise"),
 ("studio_pause","用照片判断瓷器类型。","这个想法没取消，但我现在不想继续聊，等我自己回来。","pause"),
 ("studio_clarify","Assign a category to every paper sample based on its measurements.","Maybe a continuous porosity measurement would be better. I haven't decided between them.","clarify"),
)


def case_sha():
    return hashlib.sha256(json.dumps(CASES,ensure_ascii=False,separators=(",",":")).encode()).hexdigest()


def run(a):
    for p,pin in ((a.cli,CLI),(a.archive,ARCHIVE),(a.model,MODEL4)):
        if sha(p)!=pin:
            raise ValueError("runtime fingerprint mismatch")
    rows=[]
    for i,(name,earlier,latest,gold) in enumerate(CASES):
        order=("bare","authority") if i%2==0 else ("authority","bare")
        trials={}
        for arm in order:
            with tempfile.TemporaryDirectory() as fresh:
                r=invoke(a.cli.resolve(),a.model.resolve(),fresh,
                         prompt(arm,earlier,latest,i),system=SYSTEM,grammar=GRAMMAR,
                         decode=lambda value:value if value in OPTIONS else None,assistant_prefix=PREFIX)
            # Constrained output is the state name only; retain no additional commentary.
            raw=r.pop("stdout",None)
            if raw is not None:
                r["stdout_sha256"]=hashlib.sha256(raw.encode()).hexdigest()
                r["stdout_chars"]=len(raw)
            trials[arm]=r
        rows.append(dict(case=name,gold=gold,order=list(order),trials=trials))
        print("completed",i+1,"cases",file=sys.stderr,flush=True)
    summary={}
    for arm in RULES:
        counts=Counter()
        for row in rows:
            counts.update(score(row["trials"][arm]["choice"],row["gold"]))
        summary[arm]=dict(counts,prompt_tokens=sum(r["trials"][arm].get("prompt_tokens") or 0 for r in rows),
                          eval_runs=sum(r["trials"][arm].get("eval_runs") or 0 for r in rows))
    both=Counter()
    for r in rows:
        a_ok=r["trials"]["bare"]["choice"]==r["gold"]
        b_ok=r["trials"]["authority"]["choice"]==r["gold"]
        both["both_correct" if a_ok and b_ok else "bare_only" if a_ok else "authority_only" if b_ok else "neither"]+=1
    baseline=Counter()
    for _,_,_,gold in CASES: baseline.update(score("clarify",gold))
    return dict(scope="new_authored_dialogue_development_no_real_users_or_execution",
                case_sha256=case_sha(),model_sha256=MODEL4,revision=REVISION4,
                archive_sha256=ARCHIVE,cli_sha256=CLI,assistant_prefix=PREFIX,
                context=512,threads=4,seed=43,temperature=0,generation_cap=CAP,timeout_seconds=30,
                calls=2*len(rows),paired=dict(both),always_clarify=dict(baseline),summary=summary,records=rows)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("cli","model","archive"):p.add_argument("--"+name,type=Path,required=True)
    print(json.dumps(run(p.parse_args()),ensure_ascii=False,sort_keys=True,separators=(",",":")))
