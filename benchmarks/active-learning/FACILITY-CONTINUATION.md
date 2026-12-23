# Cover regions that the already labeled examples miss

The previous [mixed sequential experiment](MIXED-SEQUENTIAL.md) clusters
only the remaining pool, regardless of how close a remaining point
already is to a labeled example. This probe instead accounts for the
coverage already bought with the first ten answers.

For pool distance d(i,j), let m(i) be the distance from row i to its
nearest acquired row. A new candidate j reduces total distance by
sum_i max(0, m(i) - d(i,j)). Larger existing sets can only decrease
m(i), so each fixed candidate's gain is nonincreasing as more examples
are added. This is a diminishing-returns coverage objective, not a
theorem about label accuracy. Choose the maximum gain, update m and
repeat without consulting any new answers until the whole batch is
selected. Exact greedy over computed floating distances, not global
optimization; equal computed gains prefer earlier source rows.

Three sequential policies start with the same ten cluster-center
examples, then request 10 and 20 more. Compare unchanged entropy,
remaining-pool KMeans centers and the new marginal coverage. A fourth
control chooses an independent one-shot center batch at each budget.
All use the same logistic fit with fit-only scaling, 32 selection
seeds, and the same 75/25 stratified development split (seed 43) within
each dataset. Pool scaling and distances use only the pool predictors.
The cancer dataset is used as a public numerical classification task,
not evidence for medical use. Digits/Wine are reused development
splits; cancer is a further development task, not a sealed test.

| Dataset | Labels | Entropy | Remaining centers | Marginal coverage | One shot |
| --- | ---: | ---: | ---: | ---: | ---: |
| Digits | 10 | 61.15% | 61.15% | 61.15% | 61.15% |
| | 20 | 62.60% | 71.58% | 78.87% | 78.30% |
| | 40 | 70.13% | 83.13% | 88.33% | 87.80% |
| Wine | 10 | 90.95% | 90.95% | 90.95% | 90.95% |
| | 20 | 94.64% | 93.40% | 97.05% | 94.83% |
| | 40 | 94.33% | 95.72% | 93.52% | 94.73% |
| Breast cancer | 10 | 87.73% | 87.73% | 87.73% | 87.73% |
| | 20 | 91.93% | 89.06% | 90.49% | 90.90% |
| | 40 | 94.81% | 90.84% | 91.93% | 91.64% |

Mean development balanced accuracy. The new rule beats remaining-pool
centers in 32/32 Digits 40-label pairs and 31/32 20-label pairs. At 40
labels its average nearest labeled distance is lower than all three
controls on every dataset (Digits 5.086 vs remaining centers 5.334,
Wine 1.348 vs 1.459, cancer 2.598 vs 2.717). Nevertheless Wine loses
23/32 pairs against remaining centers at 40 labels, and entropy wins
on mean cancer score. Improving this geometric objective is not
equivalent to improving classification. Keep the existing product
default; a useful policy selector must depend on information available
before final evaluation and be tested on untouched datasets.

The implementation precomputes an n-by-n float64 Euclidean distance
table; its storage is 14,515,272/141,512/1,451,808 bytes respectively,
not peak memory, and each greedy iteration scans all remaining
candidate rows. Two complete single-threaded runs of all four arms
took 24.288 and 24.396 seconds wall-clock for the entire script, not
a selection-latency comparison. The [raw record](facility-continuation.json)
has 1,152 stage evaluations per run with exactly repeated scores,
distance metrics and ordered-choice digest. Digits and Wine control
scores/counts are identical to the prior sequential run. All 30
active-learning tests passed; the new test verifies each greedy gain
against brute-force total distances on 80 small pools and exact
computed ties separately.

```sh
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python benchmarks/active-learning/facility_continuation.py
```

Research-only; no product algorithm change, no held-out agent
leaderboard score, no universal or SOTA claim.
