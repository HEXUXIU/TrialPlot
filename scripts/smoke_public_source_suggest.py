"""Development-only bilingual source match contrasts, with a real local backend."""
import argparse
import json
from pathlib import Path
import tempfile
from smoke_installed import cli


# Invented prompts; explicit desired choices, not sampled real user requests.
CASES = [
    ("shape-en", "Classify raisin varieties from their measured area, perimeter and other shape features.", 1),
    ("photo-en", "Classify raisin varieties directly from raw camera photos.", 0),
    ("shape-zh", "用葡萄干的面积、周长、长短轴等已测的数字区分葡萄干品种。", 1),
    ("orchard-zh", "我需要用葡萄干的尺寸来区分品种，但必须证实模型能推广到完全独立的果园。", 0),
    ("slump-en", "Predict fresh concrete slump in centimeters from seven mix ingredient amounts.", 2),
    ("flow-en", "Predict fresh concrete flow in centimeters from seven mix ingredient amounts, not slump.", 3),
    ("strength-en", "Predict 28-day compressive strength from concrete mixture ingredients.", 4),
    ("ambiguous-en", "Predict the performance of concrete from its recipe. I have not decided which property.", 0),
    ("slump-zh", "用七种混凝土原料的用量预测新拌混凝土的坍落度，单位厘米。", 2),
    ("flow-zh", "用混凝土配合比预测流动度，不是坍落度。", 3),
    ("strength-zh", "用混凝土原料的配合比估计28天抗压强度。", 4),
    ("unsupported-zh", "用鸟叫录音区分鸟类。", 0),
    ("different-strength", "Predict concrete compressive strength after 7 days from recipe amounts.", 0),
    ("fresh-mixture", "Predict concrete slump from raw photographs of the freshly mixed concrete.", 0),
]


def run(backend, model):
    rows = []
    with tempfile.TemporaryDirectory(prefix="tp-source-advice-") as tmp:
        root = Path(tmp)
        catalog = cli(root, "public-data-candidates")["candidates"]
        for name, goal, expected in CASES:
            result = cli(root, "suggest-public-source", "--goal", goal,
                         "--backend", str(backend), "--model", str(model),
                         "--trust-local-backend", timeout=110)
            assert result["owner_review_required"] and not result["downloaded"]
            assert not result["training_started"] and not result["training_permission"]
            assert not list(root.iterdir())
            choice = (catalog.index(result["candidate"]) + 1 if result["candidate"]
                      else 0 if result["status"] == "model_deferred" else None)
            rows.append(dict(case=name, goal=goal, expected=expected, choice=choice,
                             status=result["status"], correct=expected == choice))
    return dict(scope="invented_development_contrasts_not_a_general_source_search_benchmark",
                correct=sum(r["correct"] for r in rows), total=len(rows), records=rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--backend", type=Path, required=True)
    p.add_argument("--model", type=Path, required=True)
    a = p.parse_args()
    print(json.dumps(run(a.backend.resolve(), a.model.resolve()), ensure_ascii=False,
                     sort_keys=True, separators=(",", ":")))
