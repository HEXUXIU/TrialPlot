"""Post-hoc replay: request clarification when model and matcher disagree."""
from collections import Counter
import json
from pathlib import Path

from no_file_cases import DAMAGE, OPTIONS, SIZE, baseline, score_case
from no_file_variants import cases


def decide(view, owner_answer, consult):
    if owner_answer is not None:
        return baseline(view, owner_answer, "match")
    # Never pay for agreement when there is no single literal target.
    proposed = [target for target in OPTIONS if target in view.text]
    if len(proposed) != 1:
        return ("ask", OPTIONS)
    target = proposed[0]
    if {"D": DAMAGE, "S": SIZE}.get(consult()) != target:
        return ("ask", OPTIONS)
    return baseline(view, target, "match")


def replay(record):
    comparisons = record["primary"]["bare"]["cases"]
    dev = cases()
    if [r["score"]["case"] for r in comparisons] != [c[0] for c in dev]:
        raise ValueError("saved comparison does not match the development cases")
    rows = []
    totals = Counter()
    for comparison, case in zip(comparisons, dev):
        request = comparison["request"]
        # Refuse to replay a result from a different brief even with the same ID.
        if "\n原话：" + case[1].text + "<|im_end|>\n" not in request["prompt"]:
            raise ValueError(f"saved brief does not match case {case[0]}")
        consulted = []
        def consult():
            choice = request["choice"] if request["status"] == "valid" else None
            consulted.append(choice)
            return choice
        row = score_case(lambda view, answer: decide(view, answer, consult), case)
        row["model_decisions_reused"] = len(consulted)
        rows.append(row)
        for k in ("outcome_correct", "questions", "redundant_questions", "passed",
                  "model_decisions_reused"):
            totals[k] += row[k]
    return {"post_hoc_replay": True, "new_model_calls": 0, "totals": totals, "cases": rows}


if __name__ == "__main__":
    source = Path(__file__).with_name("no-file-intent-local-ab.json")
    print(json.dumps(replay(json.loads(source.read_text(encoding="utf-8"))),
                     ensure_ascii=False, indent=2))
