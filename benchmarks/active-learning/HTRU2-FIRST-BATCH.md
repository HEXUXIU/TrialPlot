# An annotation-first scientific use case: HTRU2

**Exploratory development evidence, not a final benchmark.** A scientist
may have many signal candidates but only a small budget to check them.
The question here is whether a first batch spread across measurement
space is more useful than a uniform batch when positive candidates
are relatively rare.

Data: Robert Lyon, [HTRU2, UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/372/htru2)
([DOI 10.24432/C5DK6R](https://doi.org/10.24432/C5DK6R)), CC BY 4.0.
See Lyon, Stappers, Cooper, Brooke, and Knowles (2016),
[Fifty years of pulsar candidate selection](https://doi.org/10.1093/mnras/stw656).
The dataset has 17,898 derived candidate measurements, eight numeric
features, 1,639 human-annotated pulsar candidates (9.16%), and 16,259
negative candidates. The pinned CSV passed finite and exact-duplicate
measurement checks. No sky coordinates, observation/group identifiers,
or independent survey holdout were available in the table; we cannot
exclude correlation between different rows from the same physical
source. This is not evidence of prospective discoveries.

## Fixed comparison

Five stratified shuffled same-table development folds (split seed 43);
pool 14,318–14,319 rows; review 3,579–3,580. Evaluator uses known recorded
labels only to construct stratified folds, answer selected training
requests, and score models. Selectors see only the pool measurements.
At each of 10, 20 and 40 labels, compare uniform, raw farthest-first,
standardized farthest-first and standardized one-per-KMeans-cluster
representatives. The precise policies and their seed handling reuse the
earlier [first-batch study](NATIVE-FIRST-BATCH-CENTERS.md). KMeans is
independently fitted for each budget, not a nested sequence of answers.
Eight fixed seed repetitions per fold (801–808) yield 40 paired comparisons
per budget and 480 evaluations total. The same selected-example-only
standardization and logistic regression are used by each method. If it
has seen only one class, the classifier predicts that class; those
failures count. No review examples are used by selection or fitting.
No development result is used to change any product default.

## Results

Mean balanced accuracy (mean of the two class recalls):

| Labels | Uniform | Raw farthest | Scaled farthest | Cluster centers |
|---:|---:|---:|---:|---:|
| 10 | 68.92% | 68.84% | 80.41% | 82.10% |
| 20 | 77.66% | 75.57% | 83.37% | 84.55% |
| 40 | 82.21% | 79.64% | 83.56% | 86.91% |

Mean positive-class recall (correctly flagged among known positives):

| Labels | Uniform | Raw farthest | Scaled farthest | Cluster centers |
|---:|---:|---:|---:|---:|
| 10 | 39.32% | 37.93% | 61.17% | 64.92% |
| 20 | 56.77% | 51.42% | 67.14% | 69.62% |
| 40 | 65.24% | 59.46% | 67.40% | 74.57% |

Uniform acquired **no positive at all** in 15/40, 5/40 and 1/40
runs respectively. Each geometry arm saw at least one positive in
all 40 runs at each budget. Yet raw farthest had lower mean
balanced accuracy than uniform at all three budgets, despite
that perfect acquisition hit-rate. Simply seeing a rare class is
not enough. Cluster centers acquired on average 2.625, 5.3 and
10.575 positives at the three budgets, versus uniform's 1, 1.975
and 3.425. The center-vs-uniform mean improvement was 13.18, 6.89
and 4.71 percentage points, respectively; paired wins were 25,
24 and 26 out of 40 with zero ties. Fold-average differences were
positive in all five folds, but many individual trials lost.
No independent-dataset confidence interval is inferred from the
overlapping training pools.

The 10-label centers mean (82.10%) was near the 40-label uniform
mean (82.21%), but centers won only 16 of those 40 matched
cross-budget comparisons. This is **not proof of a fourfold reduction
in annotation cost**. Real review time, uncertainty, and human label disagreements
were not measured. At 40 labels, centers also correctly rejected
99.25% of known negatives versus 99.17% for uniform. The mean
true-positive/false-positive counts per development fold run at
40 labels were 244.45/24.4 (centers), 213.85/26.975 (uniform),
and 194.925/5.7 (raw farthest). Raw farthest is worse on balanced
accuracy, but may suit a different false-alarm cost; we did not
optimize thresholds or choose that cost for a scientist. These figures
describe an archived population and do not establish a decision rule
for a new observing campaign.

## Reproduction

```sh
curl -fLsS https://archive.ics.uci.edu/static/public/372/htru2.zip -o /tmp/htru2.zip
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python benchmarks/active-learning/htru2_first_batch.py /tmp/htru2.zip
```

Archive SHA-256 `ba442c076dd22a8952700f26e38499fc1806037dcf7bea0e125e6bfba393f379`.
Full run repeated twice (17.184 s and 14.352 s elapsed, Linux
Python 3.12.16, NumPy 2.3.5, scikit-learn 1.8.0, one numerical-library
thread). The JSON, including ordered-selection hash and all integer
confusion counts, was byte-identical. Three focused evaluator tests
passed; no data is shipped in this repository. The
[raw per-run counts](htru2-first-batch.json) preserve every arm and
denominator, including negative cases. This experiment is now development
data and must not enter the confirmatory benchmark roster.
