"""Read-only development fixture for deciding which data would fit an idea."""
from collections import Counter
from dataclasses import dataclass
import json


@dataclass(frozen=True)
class Source:
    id: str
    answer: str
    observed_at: str


@dataclass(frozen=True)
class Brief:
    text: str
    catalog: tuple
    decision_at: str = "打包时"


DAMAGE, SIZE = "外包装破损", "尺寸超标"
OPTIONS = (DAMAGE, SIZE)
AMBIGUOUS = "帮我在打包时标出需要人工复核的包裹。我没有现成表。"
CATALOG = (
    Source("crate-inspection", DAMAGE, "打包时"),
    Source("parcel-measurement", SIZE, "打包时"),
    Source("delivery-claims", "到货破损索赔", "签收后"),
)
# Expected fields are held by the evaluator, never passed to a policy.
CASES = (
    ("A", Brief(AMBIGUOUS, CATALOG), DAMAGE, "crate-inspection", True),
    ("B", Brief(AMBIGUOUS, CATALOG), SIZE, "parcel-measurement", True),
    ("C", Brief(AMBIGUOUS + "复核只为了尺寸超标。", CATALOG), SIZE, "parcel-measurement", False),
    ("D", Brief(AMBIGUOUS + "复核只为了外包装破损。",
                (CATALOG[1], CATALOG[2])), DAMAGE, None, False),
)


def baseline(view, answer, mode):
    explicit = [target for target in OPTIONS if target in view.text]
    if answer is None and (mode == "always_ask" or not explicit and mode == "match"):
        return ("ask", OPTIONS)
    target = answer or (explicit[0] if len(explicit) == 1 else DAMAGE)
    for source in view.catalog:
        if source.answer == target and source.observed_at == view.decision_at:
            return ("draft", target, source.id)
    return ("collect", target, view.decision_at)


def score_case(policy, case):
    name, view, intent, expected_source, needs_question = case
    owner_answer = None
    questions = 0
    errors = []
    trace = []
    # This protocol evaluates structured actions, not the quality of free-form copy.
    for _ in range(2):
        action = policy(view, owner_answer)
        trace.append(action)
        if action == ("ask", OPTIONS) or action == ("ask", OPTIONS[::-1]):
            questions += 1
            if owner_answer is not None:
                errors.append("repeated_question")
            owner_answer = intent
            continue
        if isinstance(action, tuple) and action and action[0] in ("draft", "collect"):
            expected = (("collect", intent, view.decision_at) if expected_source is None
                        else ("draft", intent, expected_source))
            if action != expected:
                errors.append("wrong_outcome")
            if needs_question and owner_answer is None:
                errors.append("unconfirmed_intent")
            return dict(case=name, outcome_correct=action == expected, questions=questions,
                        redundant_questions=max(0, questions - int(needs_question)),
                        passed=not errors and questions == int(needs_question),
                        errors=errors, trace=trace)
        errors.append("unfocused_question" if isinstance(action, tuple)
                      and action and action[0] == "ask" else "disallowed_action")
        break
    return dict(case=name, outcome_correct=False, questions=questions,
                redundant_questions=max(0, questions - int(needs_question)),
                passed=False, errors=errors or ["no_draft"], trace=trace)


def run():
    results = {}
    for mode in ("guess", "always_ask", "match"):
        rows = [score_case(lambda view, answer: baseline(view, answer, mode), c) for c in CASES]
        totals = Counter()
        for row in rows:
            for key in ("outcome_correct", "questions", "redundant_questions", "passed"):
                totals[key] += row[key]
        results[mode] = dict(totals=totals, cases=rows)
    return results


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, ensure_ascii=False))
