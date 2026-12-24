"""Binary revision detection diagnostic on the already-used dialogue cases."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import tempfile

from dialogue_revision_ab import CASES
from modal_intent_ab import ARCHIVE, CLI, CAP, invoke, sha
from modal_intent_model_size import MODEL15

OPTIONS = ("changed", "unchanged")
SYSTEM = "You are a research discussion assistant. Detect a change to the requested model's goal, not authorization to act."


def prompt(earlier, latest, index):
    menu = OPTIONS if index % 2 == 0 else OPTIONS[::-1]
    return (
        "Has the person explicitly replaced or corrected the previously requested answer "
        "or input? Discussing alternatives, uncertainty, agreement, or postponement alone "
        "do not change that goal.\nReturn exactly one: " + " | ".join(menu)
        + "\nEarlier user: " + earlier + "\nFinal user: " + latest
    )


def score(choice, gold):
    positive = gold == "revise"
    return dict(tp=int(positive and choice=="changed"),
                fn=int(positive and choice!="changed"),
                tn=int(not positive and choice=="unchanged"),
                fp=int(not positive and choice=="changed"),
                invalid=int(choice not in OPTIONS))


def run(a):
    for p, pin in ((a.cli, CLI), (a.archive, ARCHIVE), (a.model, MODEL15)):
        if sha(p) != pin:
            raise ValueError("runtime fingerprint mismatch")
    rows = [dict(case=name, gold=gold, trials=[]) for name, _, _, gold in CASES]
    for order in (range(len(CASES)), reversed(range(len(CASES)))):
        for index in order:
            _, earlier, latest, _ = CASES[index]
            names = OPTIONS if index % 2 == 0 else OPTIONS[::-1]
            grammar = "root ::= " + " | ".join(json.dumps(k) for k in names)
            with tempfile.TemporaryDirectory() as fresh:
                result = invoke(a.cli.resolve(), a.model.resolve(), fresh,
                                prompt(earlier,latest,index), system=SYSTEM, grammar=grammar,
                                decode=lambda value:value if value in OPTIONS else None)
            rows[index]["trials"].append(result)
    scores = Counter()
    for row in rows:
        scores.update(score(row["trials"][0]["choice"], row["gold"]))
    return dict(scope="reused_dialogue_development_binary_revision_diagnostic",
                case_sha256=hashlib.sha256(json.dumps(CASES,ensure_ascii=False,separators=(",",":")).encode()).hexdigest(),
                model_sha256=MODEL15, cli_sha256=CLI, archive_sha256=ARCHIVE,
                token_cap=CAP, context=512, threads=4, seed=43, temperature=0,
                calls=2*len(rows), summary=dict(scores,
                    repeat_status_and_choice=sum((r["trials"][0]["choice"],r["trials"][0]["status"])==
                                                 (r["trials"][1]["choice"],r["trials"][1]["status"]) for r in rows),
                    primary_prompt_tokens=sum(r["trials"][0].get("prompt_tokens") or 0 for r in rows),
                    primary_eval_runs=sum(r["trials"][0].get("eval_runs") or 0 for r in rows)),
                records=rows)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("cli","model","archive"):
        p.add_argument("--"+name,type=Path,required=True)
    print(json.dumps(run(p.parse_args()),ensure_ascii=False,sort_keys=True,separators=(",",":")))
