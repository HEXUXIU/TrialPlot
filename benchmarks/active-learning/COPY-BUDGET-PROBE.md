# How much does a copied row cost?

Suppose a student has 16 annotation requests. In this deliberately
adversarial fixture, copies of 12 easy examples from one end of the
training pool can hide a less common category. Each request costs one
label, even if the selected row is a copy. An exact copy is defined by
its source identity here; the experiment never merges merely similar
measurements or looks at labels to decide which rows to merge.

There are 120 original training candidates in three regions and 120
separate, interleaved test coordinates (96 outer, 24 middle). The
middle region is the second class. Across 48 shuffle seeds per
condition, compare 16 row requests, 16 distinct requests in the same
shuffled order, or collapse copies **before** shuffling. All use the
same deterministic 1-nearest-neighbor rule and the same test set.
Labels are read only after selection. The last policy starts from the
same canonical pool and seed across copy counts.

| Extra copies per affected row | Policy | Distinct labels / 16 | Balanced accuracy | Missed middle class during labeling |
| --- | --- | ---: | ---: | ---: |
| 0 | All three (paired, identical) | 16.00 | 96.88% | 0/48 |
| 4 | Rows | 15.19 | 92.38% | 5/48 |
| 4 | Collapse after shuffle | 16.00 | 94.73% | 3/48 |
| 4 | Collapse before shuffle | 16.00 | 96.88% | 0/48 |
| 24 | Rows | 12.13 | 74.90% | 19/48 |
| 24 | Collapse after shuffle | 16.00 | 80.11% | 15/48 |
| 24 | Collapse before shuffle | 16.00 | 96.88% | 0/48 |

Skipping copies after shuffling saves label requests, but copies still
give their source more chances to appear early. With 24 extra copies,
the after-shuffle policy won 11 seeds, tied 34, and lost 3 against row
sampling. Collapsing *before* the shuffle removes this specific bias
by construction. This motivates showing the raw row count separately
from the number of eligible distinct examples before asking for a
budget, without silently treating repeated measurements as copies.

From the checkout root (standard library only):

```sh
python benchmarks/active-learning/copy_budget_probe.py
```

Two runs produced byte-identical [raw results](copy-budget-scores.jsonl).
This is a fixed synthetic stress test of acquisition math, not an
end-to-end TrialPlot run, a typical real-world effect size, or a ranking.
No product defaults changed.
