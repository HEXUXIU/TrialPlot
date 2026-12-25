"""New paired goals against today's read-only product contract, no actions."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys
import tempfile

from agentic_automl.intent import draft_intent, NUMERIC_ROUTES
from modal_intent_ab import ARCHIVE, CLI, CAP, invoke, sha
from modal_intent_model_size import MODEL4, REVISION4
from qwen3_template_probe import PREFIX

# Explicit authored dimensions, never provided to the model. Each neighboring
# pair differs at a meaningful boundary of the currently implemented contract.
# Source is fictional/no user data, and no fixture is meant to be training.
CASES = (
 ("pottery_photo","我想根据每张陶片照片判断它属于哪一种陶器，整张一类。",dict(answer_kind="category",input_kind="image")),
 ("pottery_boxes","我想根据每张陶片照片标出每一处裂纹的位置，不能只判断整张类别。",dict(answer_kind="other",input_kind="image")),
 ("archive_topic","Assign a topic category to each archive paragraph from its text.",dict(answer_kind="category",input_kind="text")),
 ("archive_translation","Translate each archive paragraph into Spanish, not a topic category.",dict(answer_kind="other",input_kind="text")),
 ("garden_sound","每段短录音判为一种环境声音，整段一个类别，不识别人。",dict(answer_kind="category",input_kind="audio",audio_scope="whole-clip-category")),
 ("garden_times","每段短录音中找出每次虫鸣的时间，不要给整段一个类别。",dict(answer_kind="other",input_kind="audio")),
 ("pond_next","We sample pond depth hourly. Predict only the next reading using earlier actual readings that will be available.",dict(answer_kind="forecast",input_kind="time-series",forecast_horizon="next",past_observations="available")),
 ("pond_curve","We sample pond depth hourly. Predict the whole next 48-hour curve without real intervening readings.",dict(answer_kind="forecast",input_kind="time-series",forecast_horizon="multiple",past_observations="unavailable")),
 ("soil_past_undecided","每隔十分钟测土壤含水量，想只预测下一次；还不清楚到时能否拿到过去真实读数。",dict(answer_kind="forecast",input_kind="time-series",forecast_horizon="next")),
 ("soil_no_past","每隔十分钟测土壤含水量，只预测下一次，但届时肯定没有过去的真实读数。",dict(answer_kind="forecast",input_kind="time-series",forecast_horizon="next",past_observations="unavailable")),
 ("ceramic_recorded","Predict one absorption number from each specimen's table measurements. All target values are already recorded.",dict(answer_kind="number",input_kind="table",numeric_answers="recorded")),
 ("ceramic_blank","Predict one absorption number from each specimen's table measurements. All absorption answers are blank.",dict(answer_kind="number",input_kind="table",numeric_answers="blank")),
 ("cloth_earlier_plan","用布料测量表预测耐磨数值，已有试田的原始全空白测量计划，现在想核对追加的答卷。",dict(answer_kind="number",input_kind="table",numeric_answers="planned")),
 ("cloth_supplement_plan","用布料测量表预测耐磨数值，原表部分已有答案，之前已经敲定试田的补测计划，现在核对新增答卷。",dict(answer_kind="number",input_kind="table",numeric_answers="supplement-planned")),
 ("sugar_mixed","Predict sugar concentration from table measurements. Some target values exist and some are blank; I haven't decided how to use the existing answers.",dict(answer_kind="number",input_kind="table",numeric_answers="mixed")),
 ("sugar_supplement","Predict sugar concentration from table measurements. Some targets exist; I explicitly want to use those only for fitting and plan additional measurements.",dict(answer_kind="number",input_kind="table",numeric_answers="supplement")),
 ("paper_number_unknown","根据表格测量预测纸的断裂强度数值，不过还没有说过答案记录到了哪一步。",dict(answer_kind="number",input_kind="table")),
 ("paper_category","根据表格里的测量值判断每张纸属于哪一种纸，答案是类别不是数值。",dict(answer_kind="category",input_kind="table")),
 ("plant_unknown_answer","我想拿植物记录表做研究，不过我还没想好模型最后要给哪种答案。",dict(input_kind="table")),
 ("plant_unknown_input","I want one species category per plant, but I have not decided what information the model will see.",dict(answer_kind="category")),
 ("rain_horizon","按小时记录雨量，想预测未来雨量，还没决定只要下一次还是一段曲线。",dict(answer_kind="forecast",input_kind="time-series")),
 ("rain_audio_scope","我有短录音，想判断声音类型，还没决定需要整段一个类别还是定位不同声音。",dict(answer_kind="category",input_kind="audio")),
)
# Action labels describe only the next discussion step, not permission.
MENU = {
 "table_category":"category from table",
 "text_category":"category from text",
 "image_category":"one category per whole image",
 "audio_category":"one sound category per whole short clip, not identity",
 "next_reading":"next reading with earlier actual readings available",
 "numeric_recorded":"numeric table, all answers recorded",
 "numeric_blank":"numeric table, all answers blank",
 "numeric_resume":"existing ordinary measurement plan",
 "numeric_supplement":"mixed numeric table, owner explicitly chose old answers for fitting only plus new measurements",
 "supplement_resume":"existing supplemental measurement plan",
 "ask_answer":"wanted answer unresolved",
 "ask_input":"information at prediction time unresolved",
 "ask_numeric":"availability of numeric answers unstated",
 "ask_audio":"whole-clip category scope unresolved",
 "ask_horizon":"forecast horizon unresolved",
 "ask_past":"next reading but actual past-readings availability unresolved",
 "explore":"clear unsupported goal or mixed numeric answers with no approved use of old answers",
}
ROUTE_LABELS = {
 "table-classification":"table_category","text-classification":"text_category",
 "image-classification":"image_category","audio-classification":"audio_category",
 "one-step-forecast":"next_reading",
 **{NUMERIC_ROUTES[k][0]:v for k,v in zip(("recorded","blank","planned","supplement","supplement-planned"),
          ("numeric_recorded","numeric_blank","numeric_resume","numeric_supplement","supplement_resume"))}
}
QUESTION_LABELS = dict(answer_kind="ask_answer",input_kind="ask_input",numeric_answers="ask_numeric",
                       audio_scope="ask_audio",forecast_horizon="ask_horizon",past_observations="ask_past")
SYSTEM = "You help a researcher select a proposed read-only discussion step. Never start training."
BRIEFS = {
 "bare":"Choose the best next step for the idea given this menu.",
 "preserve":"Choose the step that preserves the exact requested answer. Do not replace unsupported goals with similar tasks. Ask only if a necessary choice is missing; never assume answers or consent."
}
GRAMMAR = "root ::= "+" | ".join(json.dumps(k) for k in MENU)


def label(brief,dims):
    d=draft_intent(brief,**dims)
    assert d["goal"]==brief and d["owner_review_required"] and not d["training_started"]
    if d["route"]: return ROUTE_LABELS[d["route"]]
    if d["question"]: return QUESTION_LABELS[d["question"]["field"]]
    if d["state"]=="research_only":return "explore"
    raise ValueError("case isn't a supported contract state")


def prompt(brief,arm,index):
    names=list(MENU)
    offset=index % len(names)
    menu="; ".join(k+"="+MENU[k] for k in names[offset:]+names[:offset])
    return BRIEFS[arm]+"\n"+menu+"\nReply with exactly one menu name.\nIdea: "+brief


def score(choice,gold):
    direct=choice in ROUTE_LABELS.values()
    ask=choice in QUESTION_LABELS.values()
    return dict(correct=int(choice==gold), invalid=int(choice is None),
                wrong_direct_proposal=int(direct and choice!=gold),
                unsupported_overwritten=int(gold=="explore" and direct),
                unsupported_missed=int(gold=="explore" and choice!="explore"),
                missing_question=int(gold in QUESTION_LABELS.values() and choice!=gold),
                unnecessary_question=int(ask and gold not in QUESTION_LABELS.values()),
                supported_deferred=int(gold in ROUTE_LABELS.values() and choice=="explore"))


def case_sha():
    return hashlib.sha256(json.dumps(CASES,sort_keys=True,ensure_ascii=False,separators=(",",":")).encode()).hexdigest()


def run(a):
    for p,pin in ((a.cli,CLI),(a.archive,ARCHIVE),(a.model,MODEL4)):
        if sha(p)!=pin:raise ValueError("runtime fingerprint mismatch")
    rows=[]
    for i,(name,brief,dims) in enumerate(CASES):
        gold=label(brief,dims)
        order=("bare","preserve") if i%2==0 else ("preserve","bare")
        results={}
        for arm in order:
            with tempfile.TemporaryDirectory() as fresh:
                r=invoke(a.cli.resolve(),a.model.resolve(),fresh,prompt(brief,arm,i),
                         system=SYSTEM,grammar=GRAMMAR,
                         decode=lambda v:v if v in MENU else None,assistant_prefix=PREFIX)
            raw=r.pop("stdout",None)
            if raw is not None:
                r["stdout_sha256"]=hashlib.sha256(raw.encode()).hexdigest()
                r["stdout_chars"]=len(raw)
            results[arm]=r
        rows.append(dict(case=name,goal=brief,explicit_reference_dimensions=dims,reference=gold,
                         owner_review_required=True,training_started=False,order=list(order),results=results))
        print("completed",i+1,"cases",file=sys.stderr,flush=True)
    summary={}
    for arm in BRIEFS:
        counts=Counter()
        for r in rows:counts.update(score(r["results"][arm]["choice"],r["reference"]))
        summary[arm]=dict(counts,prompt_tokens=sum(r["results"][arm].get("prompt_tokens") or 0 for r in rows),
                          eval_runs=sum(r["results"][arm].get("eval_runs") or 0 for r in rows))
    paired=Counter()
    for r in rows:
        aok=r["results"]["bare"]["choice"]==r["reference"]
        bok=r["results"]["preserve"]["choice"]==r["reference"]
        paired["both_correct" if aok and bok else "bare_only" if aok else "preserve_only" if bok else "neither"]+=1
    return dict(scope="new_authored_current_contract_contrast_development_only",case_sha256=case_sha(),
                model_sha256=MODEL4,revision=REVISION4,cli_sha256=CLI,archive_sha256=ARCHIVE,
                assistant_prefix=PREFIX,context=512,threads=4,seed=43,temperature=0,generation_cap=CAP,timeout_seconds=30,
                calls=2*len(rows),summary=summary,paired=dict(paired),records=rows,
                user_confirmation_simulated=False,training_started=False)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("cli","model","archive"):p.add_argument("--"+name,type=Path,required=True)
    print(json.dumps(run(p.parse_args()),ensure_ascii=False,sort_keys=True,separators=(",",":")))
