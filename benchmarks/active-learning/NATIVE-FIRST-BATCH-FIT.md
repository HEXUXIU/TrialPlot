# Seeing every class is not a quality check

This development follow-up to [the native coverage probe](NATIVE-CLASS-COVERAGE.md)
uses its same fixed 75% pools and first 32 seeds, with 10, 20 and 40 labels.
The other 25% is a **reused development split**, not a sealed final test.
Compare uniform, raw farthest-first and standardized farthest-first on Digits
and Wine. Selections see only pool features; they are all fixed before
revealing labels. The learner is the same logistic regression with scaling
fitted on its selected rows only. An arm that sees only one class predicts
that class rather than being dropped. Balanced accuracy includes all
development classes, even those a policy did not see while fitting.

| Dataset | Labels | Uniform | Raw farthest | Scaled farthest |
| --- | ---: | ---: | ---: | ---: |
| Digits | 10 | 41.57% | 43.46% | 30.16% |
| Digits | 20 | 56.99% | 62.05% | 46.55% |
| Digits | 40 | 75.05% | 77.57% | 67.95% |
| Wine | 10 | 84.25% | 76.22% | 85.09% |
| Wine | 20 | 92.01% | 91.79% | 91.26% |
| Wine | 40 | 93.54% | 94.44% | 94.29% |

At 40 labels on Digits, both uniform and scaled farthest saw all ten
classes in 24 paired starts. Scaled still averaged 6.24 percentage points
lower within that descriptive subset. At 20 labels on Wine, both saw all
three classes in all 32 starts and scaled averaged 0.76 points lower.
Seeing every class is useful to report, but does not tell you if those
examples represent the variety within each class.

The 576 fits share two development splits; the 32 starts are not
independent datasets. This is not a causal estimate for coverage, a general
ranking of learners or a recommendation to change the default policy.
The two executions produced byte-identical [records](native-first-batch-fit.json)
on Linux, Python 3.12.16, NumPy 2.3.5 and scikit-learn 1.8.0.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python benchmarks/active-learning/native_first_batch_fit.py
```
