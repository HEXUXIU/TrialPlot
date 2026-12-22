# Did the first batch see every kind of answer?

Previous cold-start checks used a single answer versus the rest.
This development probe keeps the original 2, 3 or 10 classes of three
built-in tables. It asks about **coverage**, not prediction accuracy.
No classifier was fitted, and no held-out scores were calculated.

Use one fixed stratified 75% pool per dataset (seed 43). For each of
128 seeded pool permutations, all three methods start with the same
first record. Uniform takes a prefix of that permutation. Farthest-first
repeatedly takes the row whose nearest selected row is most distant,
either in the original features or with columns standardized using the
unlabeled pool. Only after each order is fixed is the number of distinct
answers counted. Budgets are nested; 128 draws do not mean 128 new datasets.

| Dataset | Labels | Exact uniform chance of seeing every answer | Uniform draws | Raw farthest | Scaled farthest |
| --- | ---: | ---: | ---: | ---: | ---: |
| Wine (3 classes) | 5 | 60.90% | 85/128 | 65/128 | 125/128 |
| Digits (10 classes) | 20 | 22.05% | 23/128 | 76/128 | 0/128 |
| Digits (10 classes) | 40 | 86.65% | 112/128 | 128/128 | 99/128 |
| Breast Cancer Wisconsin (2 classes) | 5 | 89.77% | 114/128 | 124/128 | 128/128 |

At five labels, it is impossible to see all ten digit classes. Mean
coverage there was 4.02 classes for uniform, 4.59 for raw and 2.98 for
scaled. At the reported 20-label budget, raw averaged 9.55 and scaled
8.11 classes. Scaling helped early coverage on Wine but hurt it on
Digits; there is no evidence for making it universal. These are repeated
draws from fixed known benchmark pools, not demonstrations of future
model quality. An actual trial doesn't know the unseen class counts at
selection time; the exact uniform reference is retrospective only.

The uniform reference uses inclusion–exclusion: for an omitted set
containing a total of s of the N pool rows, a uniform b-row subset avoids
that set with probability C(N−s,b)/C(N,b). A small exhaustive test checks
this calculation. Two runs yielded byte-identical
[records](native-class-coverage.json); no product default was changed.

From the repository root (observed with Python 3.12.16, NumPy 2.3.5
and scikit-learn 1.8.0):

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python benchmarks/active-learning/native_class_coverage.py
```
