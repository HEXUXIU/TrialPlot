# What if the first examples represent crowded regions instead of extremes?

A new exploratory first-batch arm uses the same unlabelled development
pools as [the earlier fit](NATIVE-FIRST-BATCH-FIT.md). Fit a scaler on the
pool, cluster it into exactly the requested number of groups with
seeded k-means++ (one initialization, at most 100 iterations), then choose
the real member nearest each fitted center. Distance ties use input
order. No labels are read to make these choices; a missing cluster or
too few distinct input vectors is an error, not a smaller label budget.
Train one identical logistic pipeline on that selection, with its own
scaler fitted only on labeled records.

Each first batch uses the same number of labels as its controls, but
starts from the complete selection, not one shared labeled seed. The
cluster selections for 10, 20 and 40 are separate fixed-size choices;
they are not consecutive stages of one acquisition curve. No extra
choice labels, scoring feedback, or tune-after-review round are used.
The fixed development split and all 32 seeds are reused; three
controls replay the previously recorded scores exactly.

| Dataset | Labels | Uniform | Raw farthest | Scaled farthest | Cluster centers | Difference from uniform | Paired W/T/L vs uniform |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Digits | 10 | 41.57% | 43.46% | 30.16% | 61.15% | +19.59 pp | 32/0/0 |
| Digits | 20 | 56.99% | 62.05% | 46.55% | 78.30% | +21.31 pp | 32/0/0 |
| Digits | 40 | 75.05% | 77.57% | 67.95% | 87.80% | +12.75 pp | 32/0/0 |
| Wine | 10 | 84.25% | 76.22% | 85.09% | 90.95% | +6.71 pp | 22/3/7 |
| Wine | 20 | 92.01% | 91.79% | 91.26% | 94.83% | +2.81 pp | 22/4/6 |
| Wine | 40 | 93.54% | 94.44% | 94.29% | 94.73% | +1.19 pp | 19/5/8 |

All scores are mean **development** balanced accuracy. On Digits
at 10 labels the cluster arm covers 8.41 classes on average (uniform
6.75); at 40 labels both cover nearly all classes, and the difference
in fit quality remains. On Wine the gains are smaller and the
uniform control wins some paired starts. Clustering itself spends
computation and may neglect rare groups. It is not a new clustering
algorithm, a proven universal policy, or evidence that a new tool
beats an official AutoML benchmark. Selection cost was not timed.

The promising next gate is a locked set of unused development tasks
with explicit rare-group coverage, alternative units, duplicate rows,
and selection runtime/memory. The current product has a known-class
initial seed, unlike this probe; do not replace that policy based on
these fixed-pool results.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python benchmarks/active-learning/native_first_batch_centers.py
```

[Raw aggregate records](native-first-batch-centers.json): 192
four-way comparisons, 768 fits per replay, with two byte-identical
outputs. Linux CPython 3.12.16, NumPy 2.3.5, scikit-learn 1.8.0.
Three focused tests cover deterministic center selection, exact size
and infeasible requests; all 16 active-learning tests passed.
