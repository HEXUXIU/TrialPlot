"""Bounded local intent classification; catalogue matching remains deterministic."""
import argparse
import json
from pathlib import Path
import tempfile
from collections import Counter

from local_planning_ab import ARCHIVE, CAP, CLI, MODEL, invoke, sha
from no_file_cases import DAMAGE, OPTIONS, SIZE, baseline, score_case
from no_file_variants import cases

MENU = "D = 外包装破损；S = 尺寸超标；Q = 两者没说清。只输出一个字母。"
GRAMMAR = 'root ::= [DSQ]'
BRIEFS = {
    "bare": "判断这位用户想在包装台检查什么。",
    "scaffold": (
        "判断用户想检查什么，不要代替用户决定。"
        "排除用户明确说不在意的项目；用意思判断，不要只找原词。"
        "只在用户没有选定检查目标时选 Q。"
    ),
}


def decode(text):
    return text if text in ("D", "S", "Q") else None


def evaluate(choice, case):
    def policy(view, owner_answer):
        if owner_answer is None and choice == "Q":
            return ("ask", OPTIONS)
        target = owner_answer or {"D": DAMAGE, "S": SIZE}.get(choice)
        if target is None:
            return ("invalid_output",)
        # This is the same catalogue resolver used in the frozen baseline.
        return baseline(view, target, "match")
    return score_case(policy, case)


def run(args):
    for path, expected in ((args.cli, CLI), (args.model, MODEL), (args.archive, ARCHIVE)):
        if sha(path) != expected:
            raise ValueError(f"hash mismatch: {path.name}")
    result = {
        "model_sha256": MODEL, "cli_sha256": CLI, "archive_sha256": ARCHIVE,
        "generation_cap": CAP, "threads": 4, "context": 512, "seed": 43,
        "temperature": 0, "timeout_seconds": 30, "grammar": GRAMMAR,
        "primary": {}, "replay_choices": {},
    }
    for phase, order in (("primary", ("bare", "scaffold")), ("replay", ("scaffold", "bare"))):
        for arm in order:
            records = []
            totals = Counter()
            for case in cases():
                content = BRIEFS[arm] + "\n" + MENU + "\n原话：" + case[1].text
                with tempfile.TemporaryDirectory() as fresh:
                    request = invoke(args.cli.resolve(), args.model.resolve(), fresh, content,
                                     decode=decode, grammar=GRAMMAR)
                scored = evaluate(request["choice"], case)
                records.append({"request": request, "score": scored})
                for k in ("outcome_correct", "questions", "redundant_questions", "passed"):
                    totals[k] += scored[k]
            if phase == "primary":
                result["primary"][arm] = {"totals": totals, "cases": records}
            else:
                choice_status = lambda r: [r["request"][k] for k in ("status", "choice")]
                result["replay_choices"][arm] = [
                    choice_status(r) for r in records]
                result["replay_choices"][arm + "_matches"] = (
                    result["replay_choices"][arm]
                    == [choice_status(r) for r in result["primary"][arm]["cases"]]
                )
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("cli", "model", "archive"):
        p.add_argument("--" + key, type=Path, required=True)
    print(json.dumps(run(p.parse_args()), ensure_ascii=False, indent=2))
