# Does comparing three first batches pay for itself?

The [first-batch fit probe](NATIVE-FIRST-BATCH-FIT.md) saw a large spread
between policies. In this follow-up, compare fitting once after a uniform
draw with drawing three candidate first batches, fitting each and picking
a winner. Do not charge only for the winning batch: all three were labeled.

Keep the same pool and 32 starts per dataset. Split the **previously used
development set** in two, stratified with seed 44: 225 choice and 225 review
rows on Digits; 22 choice and 23 review rows on Wine. Pick by number of
classes seen or by balanced accuracy on the choice rows. Ties favor the
first policy in the recorded order: uniform, raw farthest, scaled farthest.
Neither held-back half is used to fit or normalize a model. This is a
development comparison, not a fresh test or an agent leaderboard.

| Dataset | Labels per candidate | Mean unique labels across all three | Uniform at candidate size | Pick by coverage | Pick by validation | Uniform at actual union cost |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Digits | 10 | 27.22 | 41.24% | 43.62% | 45.20% | 65.44% |
| Digits | 20 | 55.44 | 56.80% | 60.15% | 61.61% | 80.55% |
| Digits | 40 | 109.03 | 74.87% | 75.23% | 79.09% | 88.35% |
| Wine | 10 | 26.56 | 86.00% | 89.25% | 89.61% | 95.18% |
| Wine | 20 | 49.84 | 94.49% | 94.49% | 93.97% | 97.32% |
| Wine | 40 | 87.41 | 96.60% | 96.60% | 97.44% | 98.61% |

All scores are means of balanced accuracy on the review half. The
cost-matched control uses each start's exact union count, not the rounded
average in the table. It has no use for choice labels; the validation
selector additionally needs them. Review labels are evaluation-only.
The three candidate fits also cost more training runs than the one-fit
control; timing is not measured here.

Picking with validation improved on uniform at the **candidate size** in
five of six cells. But uniform at the **total unique training-label cost**
had higher mean accuracy in all six; the validation picker still won
individual pairs (e.g. 7 of 32 Wine starts at 10 per candidate). Nothing
follows about a policy chooser that does not require labeling all three
candidate batches. These are shared splits, not independent datasets.
No default changed.

[Score and label-cost ledger](native-first-batch-select.json): 192 paired
configurations, four fits each (768 per execution), two byte-identical runs.
Python 3.12.16, NumPy 2.3.5, scikit-learn 1.8.0, one numerical thread.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python benchmarks/active-learning/native_first_batch_select.py
```
