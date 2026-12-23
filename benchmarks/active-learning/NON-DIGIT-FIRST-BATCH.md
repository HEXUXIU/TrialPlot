# Does the center policy extend beyond handwriting?

Apply the already-defined uniform, raw farthest-first, scaled
farthest-first, and scaled cluster-center rules without tuning to two
different small measurement tasks: UCI Seeds (210 wheat kernels, 7
measurements, 3 varieties; Charytanowicz et al. 2010,
[DOI](https://doi.org/10.24432/C5H30K), CC BY 4.0, pinned raw bytes
SHA-256 in the existing [source manifest](../../agentic_automl/sources.py)),
and scikit-learn's built-in Breast Cancer Wisconsin diagnostic dataset
(569 records, 30 measurements, 2 labels; a development ML dataset,
not clinical validation). Both pools have unique predictor rows.
No patient or biological replicate identifiers in these loaded arrays
are used; this cannot establish source-independent generalization.

Five stratified development folds, shuffled with fixed seed 43.
Eight selection seeds 701–708 per fold, three independent first-batch
budgets (10, 20, 40); no privileged labeled example to start.
Fold construction uses labels to keep proportions, while selection
sees only unlabeled pool predictors. Fit-only scaling and logistic
model are identical across arms; previously specified one-class
fallback remains. The reader checks the public snapshot's SHA-256
and fails on duplicate predictors, rather than silently leaking them.

| Dataset | Labels | Uniform | Raw farthest | Scaled farthest | Centers | Center − uniform | W/T/L vs uniform |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Seeds | 10 | 82.56% | 85.65% | 85.18% | 88.10% | +5.54 pp | 22/5/13 |
| | 20 | 89.88% | 90.83% | 90.89% | 90.42% | +0.54 pp | 16/9/15 |
| | 40 | 91.79% | 92.50% | 92.86% | 92.74% | +0.95 pp | 16/17/7 |
| Breast cancer | 10 | 86.54% | 78.88% | 86.56% | 90.96% | +4.41 pp | 23/2/15 |
| | 20 | 91.91% | 86.02% | 91.57% | 92.84% | +0.93 pp | 21/3/16 |
| | 40 | 94.09% | 88.60% | 95.03% | 94.60% | +0.51 pp | 20/0/20 |

Mean development balanced accuracy, unrounded for comparisons (ties
within 1e−12). The ten-label center gain over uniform is positive in
all five Seeds folds (+2.98 to +8.63 pp), but cancer folds range
−0.97 to +8.14 pp; the 20- and 40-label gains are small and some
folds favor uniform. Scaled farthest has the better mean at 40 labels
on both tasks. The excellent earlier handwriting gap is therefore not
a general improvement of that size. Multiple selection seeds on the
same folds are correlated, not independent tasks; these existing
development datasets cannot act as a new confirmatory ranking.

```sh
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python benchmarks/active-learning/non_digit_first_batch.py --allow-public-data
```

[Raw aggregates](non-digit-first-batch.json): 240 paired four-way
comparisons, 960 fits per replay; both complete outputs byte-identical.
All 23 active-learning tests pass. No product selection default
changed, no clinical inference recommendation or general SOTA claim.
