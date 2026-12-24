# Do the first recorded answers help choose the next ones?

Development-only evaluation on the previously inspected public
[acoustic](AIRFOIL-DESIGN-DEV.md), [concrete](CONCRETE-REGRESSION-DEV.md)
and [yacht](YACHT-BLEND-DEV.md) tables. No fresh domain holdout,
new physical measurement campaign, model-agent ranking or product default.

## Matched experiment

Each of the five existing whole-group folds and four fixed seeds per
table starts with the **same 12 representative** candidate records.
Acquire 12 more and then 24 more (12 → 24 → 48 total). The same
Ridge and ExtraTrees32 recipes are fitted after each acquisition and
both scored on the separate outer review only after all acquisition
trajectories are complete. No automatic recipe selection. A query
function has no answer argument; its disagreement is computed from
models fitted only on already acquired labels. It sees training-pool
inputs (including unacquired inputs), never outer review. No answers
within a batch are read until the batch is fixed. All arms use the same
seeded priority order for deterministic ties.

Four policies:

* **Uniform**: take the next unacquired records in the seeded order.
* **Maximin**: take the farthest record from any acquired or already
  proposed one, over squared Euclidean distances between standardized
  training-pool inputs. Update nearest distance after every choice.
* **Disagreement**: prioritize absolute difference between predictions
  from Ridge and ExtraTrees. This is not a calibrated uncertainty bound.
* **Rank-distance**: multiply the minimum squared distance by
  (1 + R(d)/N), where (R(d)) counts remaining points whose
  disagreement is no larger than (d), and (N) is the number
  remaining at batch start. This bounds the effect of disagreement to
  a 1–2 multiplier, tied values get identical ranks, monotonically
  transformed disagreement yields the same ordering, and constant
  disagreement exactly reduces to maximin. No hyperparameter search;
  labels cannot affect the within-batch update.

60 paired trajectories per policy, 240 total, 720 rounds × two learned
fits = 1,440 fits. The control also computes predictions/disagreement
before the next batch, so the same number of learned fits and label
budgets does not imply the same selection runtime. Training and
evaluation remain local CPU, one thread. Identical first-12 predictions:
240 round records reproduce the two fixed recipe MAEs from the prior
ledgers exactly (both error metrics for yacht). Different data sources
have different units and cannot be meaningfully pooled by raw error.

Frozen script SHA-256 before scores:
`876c736e79388c404c2ec8890c3771f9e5d0165562c75d6eeb2786952883674a`.

## Observations

Each row below is 20 matched development cases. Mean outer MAE,
**Ridge / ExtraTrees**, in the respective answer units.

| Source | Answers | Uniform | Maximin | Disagreement | Rank-distance |
|---|---:|---:|---:|---:|---:|
| Acoustic |24|4.037 / 4.455|4.262 / 4.172|4.381 / 4.279|4.315 / 4.177|
| Acoustic |48|3.933 / 3.922|4.328 / 3.911|4.562 / 4.139|4.465 / 4.012|
| Concrete |24|10.196 / 10.152|10.504 / 11.222|10.413 / 10.762|10.635 / 11.364|
| Concrete |48|9.232 / 8.038|10.022 / 10.079|10.228 / 9.101|10.114 / 9.995|
| Yacht |24|7.251 / 2.623|9.550 / 1.303|7.265 / 5.532|9.022 / 1.486|
| Yacht |48|7.358 / 0.956|9.867 / 1.131|6.960 / 2.185|9.747 / 1.182|

The supposed feedback advantage is not universal: on concrete at
48 answers, rank-distance covers 44.85 groups on average versus
43.9 for uniform, but ExtraTrees MAE rises 24.35% (zero wins out of
20). Disagreement alone lowers group coverage to 32.75 with 13.23%
higher tree MAE (3/20 wins). More distinct groups is not a sufficient
proxy for utility. In contrast, yacht at 24 answers exhibits the
large maximin/tree improvement (2.623 → 1.303; 19/20 wins), but
the same method worsens Ridge (7.251 → 9.550; 0/20 wins). Both the
extra rounds and downstream model matter; the rank-distance mixture
does not outperform maximin in that cell. At 48 yacht answers uniform
tree overtakes maximin on average, despite the earlier advantage.
Worst errors also differ: yacht 24/tree 23.062 → 8.360, concrete
48/tree 33.020 → 36.113. Do not infer deployment safety or independent
experimental validity.

No overall candidate is promoted. The most useful next comparison is
a validation-only selection rule *between* acquisition decisions
(keeping independent review shut), costed with the extra validation
answers and fits. The current product's one-batch representative and
uniform options remain untouched.

## Reproducibility

```sh
cd benchmarks/active-learning
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
python regression_sequential_dev.py /path/to/airfoil.zip /path/to/concrete.csv /path/to/yacht.zip
```

Two runs byte-identical: raw 77,117 bytes (including terminal newline),
SHA-256 `ede3cd253e3eaf7b33be48f98f164f772d885d40f1ced1493bfe7f257c044609`.
[Compressed ledger](regression-sequential-dev.json.gz) 22,552 bytes,
SHA-256 `70b0a3bca1da74434f5872494241bc7a21a2d21eb6ed7d357889f397c1b06219`.
Each dataset records the input archive/CSV fingerprint and exact
ordered acquisition-position digest. Tests check deterministic ties,
direct greedy geometry, constant-disagreement and rank invariance,
full remaining-pool exhaustion, invalid arguments and guarded answer
access/nested budgets. Changing every never-acquired answer does not
change any query or model output. All observations are developmental.
