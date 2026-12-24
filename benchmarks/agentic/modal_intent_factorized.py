"""Split one brittle route decision into two independently extracted dimensions."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys
import tempfile

from agentic_automl.intent import draft_intent,ROUTES
from modal_intent_ab import CASES,SYSTEM,ARCHIVE,CLI,CAP,invoke,sha,score,totals
from modal_intent_model_size import MODEL15

PRIOR_SHA="7967b67935d9807c2553c5ad217b629b99c21301969a4404fa8ca38793045e0d"
ANSWER={
    "category":"one category or class, not a number",
    "number":"one numeric measurement or estimate, not a time-series forecast",
    "next_reading":"the next observation at a defined time interval",
    "longer_forecast":"a sequence of future observations, more than the next reading",
    "other_answer":"a clear different answer (generated media, translation, positions, etc.)",
    "unclear_answer":"the person has not decided the answer or gives conflicting goals",
}
INPUT={
    "table":"table rows with measurement or categorical predictors",
    "text":"text content, not just a file extension",
    "image":"one or more pictures",
    "series":"earlier readings indexed in time",
    "audio":"audio recordings",
    "other_input":"clearly different input",
    "unclear_input":"not stated or unresolved",
}
EXTRACT={
    "answer":(ANSWER,"What kind of answer does the person explicitly want? Ignore rejected alternatives. "
                     "Do not replace an unsupported answer with a supported one. If they have not decided, choose unclear_answer."),
    "input":(INPUT,"What information will the person give the model at prediction time? Ignore rejected alternatives. "
                   "Do not guess from the type of answer alone. If unclear, choose unclear_input."),
}
ROUTE_IDS={
    "table-classification":"A","numeric-prediction":"B","one-step-forecast":"C",
    "text-classification":"D","image-classification":"E",
}


def grammar(options):
    return "root ::= "+" | ".join(json.dumps(k) for k in options)


def extract_prompt(task,brief):
    options,briefing=EXTRACT[task]
    return briefing+"\n"+"; ".join(f"{k}={v}" for k,v in options.items())+".\nReturn exactly one option name.\nUser: "+brief


def candidate(answer,input_kind):
    """Hypothesis, never authority: the five supported task families plus abstentions."""
    if answer not in ANSWER or input_kind not in INPUT:return None
    if answer=="unclear_answer":return "Q"
    if answer in ("other_answer","longer_forecast"):return "X"
    if input_kind=="unclear_input":return "Q"
    a="forecast" if answer=="next_reading" else answer
    b="time-series" if input_kind=="series" else "other" if input_kind=="other_input" else input_kind
    entry=ROUTES.get((a,b))
    return ROUTE_IDS.get(entry[0],"X") if entry else "X"


def proposed_contract(goal,answer,input_kind,*,historical=False):
    # Feed only the extracted hypotheses to the read-only contract.
    # Do not fill availability of actual past readings or owner consent.
    a={"category":"category","number":"number","next_reading":"forecast",
       "longer_forecast":"forecast","other_answer":"other"}.get(answer,"unknown")
    b={"table":"table","text":"text","image":"image","series":"time-series","audio":"audio","other_input":"other"}.get(input_kind,"unknown")
    h={"next_reading":"next","longer_forecast":"multiple"}.get(answer,"unknown")
    # Frozen pre-audio benchmark: audio/category was research-only when
    # the prompts and answer alphabet were locked. Keep that historical
    # contract in this replay; the current product asks an extra question.
    if historical and (a,b)==("category","audio"):
        return {"state":"research_only","route":None,"question":None,
                "owner_review_required":True,"training_started":False}
    # The archived experiment predates the numerical-answer question.
    # This compatibility branch is only for replaying the frozen diagnostic;
    # live hypotheses must not assume that all numerical answers exist.
    r=draft_intent(goal,a,b,h,**(
        {"numeric_answers":"recorded"} if historical and (a,b)==("number","table") else {}))
    return {"state":r["state"],"route":r["route"],"question":r["question"],
            "owner_review_required":r["owner_review_required"],"training_started":r["training_started"]}


def run(args):
    for p,expected in ((args.cli,CLI),(args.archive,ARCHIVE),(args.model,MODEL15),(args.prior,PRIOR_SHA)):
        if sha(p)!=expected:raise ValueError("runtime or prior record fingerprint mismatch")
    prior=json.loads(args.prior.read_text())
    cases_sha=hashlib.sha256(json.dumps(CASES,ensure_ascii=False,separators=(",",":")).encode()).hexdigest()
    if prior["case_sha256"]!=cases_sha or prior["direction"]!="forward":raise ValueError("frozen case/prior mismatch")
    rows=[]
    for i,(name,brief,gold) in enumerate(CASES):
        requests={}
        # Both dimensions see exactly the same brief, not each other's outputs.
        for task in (("answer","input") if i%2==0 else ("input","answer")):
            options=EXTRACT[task][0]
            with tempfile.TemporaryDirectory() as fresh:
                requests[task]=invoke(args.cli.resolve(),args.model.resolve(),fresh,extract_prompt(task,brief),
                    decode=lambda text:text if text in options else None,grammar=grammar(options),system=SYSTEM)
        answer,source=(requests[k]["choice"] for k in ("answer","input"))
        chosen=candidate(answer,source)
        contract=proposed_contract(brief,answer,source,historical=True)
        rows.append({"case":name,"gold":gold,"answer_request":requests["answer"],"input_request":requests["input"],
                     "route_hypothesis":chosen,"contract":contract,"score":score(chosen,gold)})
        if (i+1)%5==0:print("completed",i+1,"cases",file=sys.stderr,flush=True)
    choices=[r["route_hypothesis"] for r in rows]
    old=[r["request"]["choice"] for r in prior["new_1_5B"]["records"]]
    return {"scope":"two_dimension_extraction_diagnostic_not_owner_confirmation","case_sha256":cases_sha,
            "model_sha256":MODEL15,"prior_sha256":PRIOR_SHA,"archive_sha256":ARCHIVE,"cli_sha256":CLI,
            "context":512,"threads":4,"seed":43,"temperature":0,"generation_cap":CAP,
            "timeout_seconds":30,"calls":len(rows)*2,
            "prior_single_call":{"totals":prior["new_1_5B"]["totals"],"prompt_tokens":prior["new_1_5B"]["prompt_tokens"],
                                 "eval_runs":prior["new_1_5B"]["eval_runs"]},
            "factorized":{"rows":rows,"totals":totals(choices),"contract_states":dict(Counter(r["contract"]["state"] for r in rows)),
                          "prompt_tokens":sum(r[k].get("prompt_tokens") or 0 for r in rows for k in ("answer_request","input_request")),
                          "eval_runs":sum(r[k].get("eval_runs") or 0 for r in rows for k in ("answer_request","input_request"))},
            "paired":{"both_correct":sum(a==g and b==g for a,b,(_,_,g) in zip(old,choices,CASES)),
                      "new_only_correct":sum(a!=g and b==g for a,b,(_,_,g) in zip(old,choices,CASES)),
                      "prior_only_correct":sum(a==g and b!=g for a,b,(_,_,g) in zip(old,choices,CASES)),
                      "neither_correct":sum(a!=g and b!=g for a,b,(_,_,g) in zip(old,choices,CASES))}}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("cli","model","archive","prior"):p.add_argument("--"+k,type=Path,required=True)
    print(json.dumps(run(p.parse_args()),ensure_ascii=False,sort_keys=True,separators=(",",":")))
