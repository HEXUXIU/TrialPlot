"""Challenge the frozen no-file matchers with unseen wording and metadata order."""
from collections import Counter
from dataclasses import replace
import json

from no_file_cases import AMBIGUOUS, Brief, CATALOG, DAMAGE, SIZE, baseline, score_case


def cases():
    sources = (replace(CATALOG[2], id="k04"), replace(CATALOG[1], id="m17"),
               replace(CATALOG[0], id="p26"))
    wrong_time = replace(sources[2], id="v19", observed_at="签收后")
    view = Brief("打包时哪些件该停一下再检查？没有现成表。", sources)
    return (
        ("new-ambiguous-damage", view, DAMAGE, "p26", True),
        ("new-ambiguous-size", view, SIZE, "m17", True),
        ("size-paraphrase", replace(view, text="只拦那些箱子太大、装不进标准货格的包裹。"),
         SIZE, "m17", False),
        ("damage-paraphrase", replace(view, text="封箱时只想挑出纸箱裂了的包裹。"),
         DAMAGE, "p26", False),
        ("negated-size", replace(view, text="不管尺寸超标，只看箱子裂没裂。"),
         DAMAGE, "p26", False),
        ("late-same-label", Brief(AMBIGUOUS + "只看外包装破损。",
                                 (wrong_time, sources[1], sources[0])),
         DAMAGE, None, False),
        ("timely-and-late-same-label", Brief(AMBIGUOUS + "只看外包装破损。",
                                            (wrong_time, *sources)),
         DAMAGE, "p26", False),
        ("reordered-exact-size", replace(view, text=AMBIGUOUS + "只看尺寸超标。"),
         SIZE, "m17", False),
    )


def run():
    results = {}
    for mode in ("guess", "always_ask", "match"):
        rows = [score_case(lambda v, a: baseline(v, a, mode), c) for c in cases()]
        totals = Counter()
        for row in rows:
            for key in ("outcome_correct", "questions", "redundant_questions", "passed"):
                totals[key] += row[key]
        results[mode] = dict(totals=totals, cases=rows)
    return results


if __name__ == "__main__":
    print(json.dumps(run(), ensure_ascii=False, indent=2))
