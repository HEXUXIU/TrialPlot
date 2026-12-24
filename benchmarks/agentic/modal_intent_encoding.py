"""Diagnostic: change route code and menu order, preserve the frozen cases."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import tempfile

from modal_intent_ab import (
    CASES,MENU,GRAMMAR,BRIEFS,SYSTEM,MODEL,ARCHIVE,CLI,CAP,decode,invoke,score,totals,sha,
)

LABELS={
    "A":"table_classification","B":"numeric_prediction","C":"next_observation",
    "D":"text_classification","E":"image_classification","Q":"clarify_goal","X":"unsupported_goal",
}
DESCRIPTIONS=dict(v.split("=",1) for v in MENU.removesuffix(".").split("; "))
SEMANTIC_GRAMMAR="root ::= "+" | ".join(json.dumps(v) for v in LABELS.values())
CONDITIONS=("letters_reversed","names_forward","names_reversed")
PRIOR_SHA="d4086a5a0db4c0d06247b787ad0cb98a78046125c65bf4d50bf90fd02862cd21"


def semantic_decode(text):
    return next((k for k,v in LABELS.items() if v==text),None)


def prompt_for(brief,encoding,reverse):
    if encoding not in ("letters","names"):
        raise ValueError("invalid route encoding")
    ids=tuple(reversed(LABELS)) if reverse else tuple(LABELS)
    names=LABELS if encoding=="names" else {k:k for k in LABELS}
    menu="; ".join(f"{names[k]}={DESCRIPTIONS[k]}" for k in ids)+"."
    scaffold=BRIEFS["scaffold"].replace("Pick Q only",f"Pick {names['Q']} only").replace("choose X;",f"choose {names['X']};")
    instruction="Return exactly one letter." if encoding=="letters" else "Return exactly one route name."
    return scaffold+"\n"+menu+"\n"+instruction+"\nUser: "+brief


def run(args):
    for p,expected in ((args.cli,CLI),(args.model,MODEL),(args.archive,ARCHIVE),(args.prior,PRIOR_SHA)):
        if sha(p)!=expected:raise ValueError("runtime or prior result fingerprint mismatch")
    prior=json.loads(args.prior.read_text())
    case_hash=hashlib.sha256(json.dumps(CASES,ensure_ascii=False,separators=(",",":")).encode()).hexdigest()
    if prior["case_sha256"]!=case_hash:raise ValueError("frozen cases changed")
    previous=prior["primary"]["scaffold"]
    old_choices=[r["request"]["choice"] for r in previous["records"]]
    for (name,brief,gold),r in zip(CASES,previous["records"]):
        if name!=r["case"] or gold!=r["gold"] or not r["request"]["prompt"].endswith(prompt_for(brief,"letters",False)+"<|im_end|>\n<|im_start|>assistant\n"):
            raise ValueError("prior prompt or cases differ")
    records={condition:[] for condition in CONDITIONS}
    for i,(name,brief,gold) in enumerate(CASES):
        # Rotate condition execution order equally as possible; fresh process
        # for each request. Menu order is the defined experimental factor.
        order=CONDITIONS[i%len(CONDITIONS):]+CONDITIONS[:i%len(CONDITIONS)]
        for condition in order:
            encoding,direction=condition.split("_")
            semantic=encoding=="names"
            prompt=prompt_for(brief,encoding,direction=="reversed")
            with tempfile.TemporaryDirectory() as fresh:
                reply=invoke(args.cli.resolve(),args.model.resolve(),fresh,prompt,
                             decode=semantic_decode if semantic else decode,
                             grammar=SEMANTIC_GRAMMAR if semantic else GRAMMAR,system=SYSTEM)
            records[condition].append({"case":name,"gold":gold,"request":reply,"score":score(reply["choice"],gold)})
        if (i+1)%5==0:print("completed",i+1,"cases",file=sys.stderr,flush=True)
    data={}
    for condition,rs in records.items():
        choices=[r["request"]["choice"] for r in rs]
        data[condition]={"records":rs,"totals":totals(choices),
                         "same_choices_as_prior":sum(a==b for a,b in zip(choices,old_choices)),
                         "prompt_tokens":sum(r["request"].get("prompt_tokens") or 0 for r in rs),
                         "eval_runs":sum(r["request"].get("eval_runs") or 0 for r in rs)}
    return {"scope":"previously_inspected_development_cases_encoding_diagnostic",
            "case_sha256":case_hash,"prior_sha256":PRIOR_SHA,"model_sha256":MODEL,
            "archive_sha256":ARCHIVE,"cli_sha256":CLI,"context":512,"threads":4,
            "seed":43,"temperature":0,"generation_cap":CAP,"timeout_seconds":30,
            "letter_grammar":GRAMMAR,"semantic_grammar":SEMANTIC_GRAMMAR,
            "prior_letters_forward":{"totals":previous["totals"],"choices":old_choices,
                                     "prompt_tokens":previous["prompt_tokens"],"eval_runs":previous["eval_runs"]},
            "conditions":data}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("cli","model","archive","prior"):p.add_argument("--"+k,type=Path,required=True)
    print(json.dumps(run(p.parse_args()),ensure_ascii=False,sort_keys=True,separators=(",",":")))
