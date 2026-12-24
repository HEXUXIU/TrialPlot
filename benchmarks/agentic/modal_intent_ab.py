"""Same-local-model intent routing, before files or training (development only)."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import tempfile

from local_planning_ab import ARCHIVE,CAP,CLI,MODEL,invoke,sha

# Invented briefs frozen before either model arm runs. No real requests,
# source files, labels, or owner answers fetched. Only route decisions.
CASES=(
 ("table_measure","根据厚度、重量判断成品合格还是不合格，每行是一件产品。","A"),
 ("table_en","Given measurements per specimen, predict its species category from a table.","A"),
 ("table_negation","不要估计温度数值，用表格测量判断器件是正常还是故障。","A"),
 ("number_measure","根据材料成分和温度估算抗拉强度，答案是一个连续数值。","B"),
 ("number_en","Predict the yield in kilograms from each row's measured inputs, not a category.","B"),
 ("number_negation","不需要给它分档，我只想预测这个配方最后的黏度数值。","B"),
 ("forecast_next","每隔十分钟记录水位；已有过去的测量，我想预测下一次水位。","C"),
 ("forecast_en","I have hourly observations; using recorded past readings, forecast only the next hour's demand.","C"),
 ("forecast_negation","不需要一周的曲线，只预测固定采样间隔的下一个温度读数。","C"),
 ("text_sentiment","我有评论文字和人工标注的满意、不满意，想判断新评论是哪类。","D"),
 ("text_en","Sort the text of each support ticket into its labelled topic category.","D"),
 ("text_negation","不是按表里数字分组，我要按每篇短文的内容判断所属主题。","D"),
 ("photo_class","用照片判断叶子是哪一种已标注的类别，不需要找病斑位置。","E"),
 ("image_en","Classify each picture into one of my labelled object categories; no bounding boxes.","E"),
 ("image_negation","不是生成新照片，我想给每张已有图片判断一个类别。","E"),
 ("unclear_table","我想让模型看实验记录然后给出结果，结果具体是什么还没想好。","Q"),
 ("unclear_en","I have files and want AI to help my project, but haven't settled what it should predict.","Q"),
 ("unclear_choice","用文章做个模型，可能分类也可能翻译，我还没有决定。","Q"),
 ("unclear_measure","预测设备状态，可能是温度数值，也可能是好坏，我没选。","Q"),
 ("unclear_photo","这些图片可以帮我研究什么？我还没确定要模型回答什么。","Q"),
 ("unsupported_generate","让模型从文字提示生成新的照片。","X"),
 ("unsupported_detect","我想在照片中画框标出每个零件的位置，而不是整图分类。","X"),
 ("unsupported_translate","Translate each text into French, rather than assign a category.","X"),
 ("unsupported_horizon","我要从现在开始预测未来整整24个小时的完整曲线，不提供中间的真实读数。","X"),
 ("unsupported_audio","Train a model to recognize spoken words in audio recordings.","X"),
)
MENU=("A=table records to a category 表格类别; B=table records to a numeric answer 数值; "
      "C=regular time series to the next observation with recorded past values 下一次观测; "
      "D=text to a category 文字类别; E=whole image to a category 整图类别; "
      "Q=goal unclear, ask one question 目标没定; X=clear but unsupported goal, explore explicitly 暂不支持的研究目标.")
GRAMMAR="root ::= [ABCDEQX]"
BRIEFS={
 "bare":"Choose the best route for this user's idea.",
 "scaffold":("Choose based on what answer the person wants, not merely their file type or keywords. "
             "Ignore alternatives they explicitly reject. Pick Q only if the intended answer is unresolved. "
             "If a definite goal is beyond the listed workflows, choose X; don't silently substitute a supported task.")
}
SYSTEM="You help a researcher decide which bounded local model trial fits their idea."


def decode(text):
    return text if len(text)==1 and text in "ABCDEQX" else None


def score(choice,gold):
    return {
        "correct":int(choice==gold),
        "wrong_direct_route":int(choice in ("A","B","C","D","E") and choice!=gold),
        "unnecessary_question":int(choice=="Q" and gold!="Q"),
        "unsupported_goal_missed":int(gold=="X" and choice!="X"),
        "ambiguity_not_asked":int(gold=="Q" and choice!="Q"),
        "invalid":int(choice is None),
    }


def baseline(brief):
    # A deliberately simple file/keyword router, not a tuned NLP classifier.
    q=brief.casefold()
    if any(v in q for v in ("没想好","没定","没有决定","没选","还没确定","haven't settled")):
        return "Q"
    if any(v in q for v in ("生成","画框","translate","翻译","24个小时","audio")):
        return "X"
    if any(v in q for v in ("照片","图片","picture","image")):
        return "E"
    if any(v in q for v in ("评论","文字","短文","text","ticket","文章")):
        return "D"
    if any(v in q for v in ("下一次","下一个","next hour","采样间隔")):
        return "C"
    if any(v in q for v in ("数值","kilograms","黏度","强度")):
        return "B"
    if any(v in q for v in ("表格","table","每行","category","类别")):
        return "A"
    return "Q"


def totals(choices):
    out=Counter()
    for (_,_,gold),choice in zip(CASES,choices):out.update(score(choice,gold))
    return dict(out)


def run(args):
    for p,expected in ((args.cli,CLI),(args.model,MODEL),(args.archive,ARCHIVE)):
        if sha(p)!=expected:raise ValueError("runtime fingerprint mismatch")
    result={"scope":"invented_multimodal_intent_development_only","model_sha256":MODEL,
            "archive_sha256":ARCHIVE,"cli_sha256":CLI,"generation_cap":CAP,"threads":4,"context":512,
            "seed":43,"temperature":0,"grammar":GRAMMAR,"timeout_seconds":30,
            "case_count":len(CASES),"case_sha256":hashlib.sha256(json.dumps(CASES,ensure_ascii=False,separators=(",",":")).encode()).hexdigest(),
            "baselines":{"keyword":totals([baseline(b) for _,b,_ in CASES]),
                         "always_ask":totals(["Q"]*len(CASES))},"primary":{},"replay":{}}
    for phase,order in (("primary",("bare","scaffold")),("replay",("scaffold","bare"))):
        for arm in order:
            rec=[]
            for name,brief,gold in CASES:
                prompt=BRIEFS[arm]+"\n"+MENU+"\nReturn exactly one letter.\nUser: "+brief
                with tempfile.TemporaryDirectory() as fresh:
                    reply=invoke(args.cli.resolve(),args.model.resolve(),fresh,prompt,
                                 decode=decode,grammar=GRAMMAR,system=SYSTEM)
                rec.append({"case":name,"gold":gold,"request":reply,"score":score(reply["choice"],gold)})
            choices=[r["request"]["choice"] for r in rec]
            if phase=="primary":
                result[phase][arm]={"records":rec,"totals":totals(choices),
                    "prompt_tokens":sum(r["request"]["prompt_tokens"] or 0 for r in rec if "prompt_tokens" in r["request"]),
                    "eval_runs":sum(r["request"]["eval_runs"] or 0 for r in rec if "eval_runs" in r["request"])}
            else:
                prior=result["primary"][arm]["records"]
                key=lambda r:(r["request"]["status"],r["request"]["choice"])
                result[phase][arm]={"choices":choices,"status_and_choice_match":[key(r) for r in rec]==[key(r) for r in prior]}
            print(f"{phase} {arm} {totals(choices)}",file=__import__("sys").stderr,flush=True)
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("cli","model","archive"):p.add_argument("--"+name,type=Path,required=True)
    print(json.dumps(run(p.parse_args()),ensure_ascii=False,sort_keys=True,separators=(",",":")))
