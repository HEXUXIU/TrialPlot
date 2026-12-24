"""Same frozen intent interface with pinned official Qwen checkpoints."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys
import tempfile

from modal_intent_ab import CASES,SYSTEM,MODEL,ARCHIVE,CLI,CAP,invoke,sha,score,totals
from modal_intent_encoding import prompt_for,semantic_decode,SEMANTIC_GRAMMAR

MODEL15="6a1a2eb6d15622bf3c96857206351ba97e1af16c30d7a74ee38970e434e9407e"
REVISION="91cad51170dc346986eccefdc2dd33a9da36ead9"
MODEL4="7485fe6f11af29433bc51cab58009521f205840f5b4ae3a32fa7f92e8534fdf5"
REVISION4="bc640142c66e1fdd12af0bd68f40445458f3869b"
CHECKPOINTS={"1.5b":(MODEL15,REVISION,"new_1_5B"),"4b":(MODEL4,REVISION4,"new_4B")}
ENCODING_SHA="399366477804796dcc8da3fc5a2f59ebb7a70cd575320fe56776e2e6ea181309"


def run(args):
    checkpoint=getattr(args,"checkpoint","1.5b")
    if checkpoint not in CHECKPOINTS:
        raise ValueError("unknown pinned checkpoint")
    model_pin,revision,result_key=CHECKPOINTS[checkpoint]
    for p,expected in ((args.cli,CLI),(args.archive,ARCHIVE),(args.model,model_pin),(args.prior,ENCODING_SHA)):
        if sha(p)!=expected:raise ValueError("runtime or prior result fingerprint mismatch")
    prior=json.loads(args.prior.read_text())
    case_hash=hashlib.sha256(json.dumps(CASES,ensure_ascii=False,separators=(",",":")).encode()).hexdigest()
    if prior["case_sha256"]!=case_hash:raise ValueError("the frozen cases changed")
    reverse=args.direction=="reverse"
    before=prior["conditions"]["names_reversed" if reverse else "names_forward"]
    if len(before["records"])!=len(CASES):raise ValueError("prior case count differs")
    for (name,brief,gold),r in zip(CASES,before["records"]):
        if (r["case"]!=name or r["gold"]!=gold
                or not r["request"]["prompt"].endswith(prompt_for(brief,"names",reverse)+"<|im_end|>\n<|im_start|>assistant\n")):
            raise ValueError("prior case or prompt differs")
    records=[]
    for i,(name,brief,gold) in enumerate(CASES):
        with tempfile.TemporaryDirectory() as fresh:
            reply=invoke(args.cli.resolve(),args.model.resolve(),fresh,prompt_for(brief,"names",reverse),
                         decode=semantic_decode,grammar=SEMANTIC_GRAMMAR,system=SYSTEM)
        if reply["prompt_sha256"]!=before["records"][i]["request"]["prompt_sha256"]:
            raise ValueError("prompt bytes changed")
        records.append({"case":name,"gold":gold,"request":reply,"score":score(reply["choice"],gold)})
        if (i+1)%5==0:print("completed",i+1,"cases",file=sys.stderr,flush=True)
    choices=[r["request"]["choice"] for r in records]
    prior_choices=[r["request"]["choice"] for r in before["records"]]
    return {"scope":"previously_inspected_development_cases_different_checkpoint",
            "case_sha256":case_hash,"prior_sha256":ENCODING_SHA,"model_sha256":model_pin,"revision":revision,
            "archive_sha256":ARCHIVE,"cli_sha256":CLI,"direction":args.direction,"context":512,"threads":4,
            "seed":43,"temperature":0,"generation_cap":CAP,"timeout_seconds":30,"grammar":SEMANTIC_GRAMMAR,
            "prior_0_5B":{"model_sha256":MODEL,"totals":before["totals"],"choices":prior_choices,
                          "prompt_tokens":before["prompt_tokens"],"eval_runs":before["eval_runs"]},
            result_key:{"records":records,"totals":totals(choices),"choice_counts":dict(Counter(c if c is not None else "INVALID" for c in choices)),
                        "prompt_tokens":sum(r["request"].get("prompt_tokens") or 0 for r in records),
                        "eval_runs":sum(r["request"].get("eval_runs") or 0 for r in records)},
            "paired":{"both_correct":sum(a==g and b==g for a,b,(_,_,g) in zip(prior_choices,choices,CASES)),
                      "new_only_correct":sum(a!=g and b==g for a,b,(_,_,g) in zip(prior_choices,choices,CASES)),
                      "prior_only_correct":sum(a==g and b!=g for a,b,(_,_,g) in zip(prior_choices,choices,CASES)),
                      "neither_correct":sum(a!=g and b!=g for a,b,(_,_,g) in zip(prior_choices,choices,CASES))}}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("cli","model","archive","prior"):p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--direction",choices=("forward","reverse"),required=True)
    p.add_argument("--checkpoint",choices=tuple(CHECKPOINTS),default="1.5b")
    print(json.dumps(run(p.parse_args()),ensure_ascii=False,sort_keys=True,separators=(",",":")))
