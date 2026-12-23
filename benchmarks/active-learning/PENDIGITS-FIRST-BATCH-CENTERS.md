# First-batch cluster representatives with unseen writers

Apply the unchanged [cluster choice](NATIVE-FIRST-BATCH-CENTERS.md)
to the existing [PenDigits development folds](../agentic/PENDIGITS-HOLDOUT.md).
Only the pinned official **training** cohort is parsed. The five folds
each retain samples from six writers for review, with the remaining
24 writers in the unlabelled pool. No writer appears in both roles;
all predictor vectors in the cohort are distinct. The official test
member is not parsed for this experiment. The five folds were
previously used to study selection policies, not frozen confirmation.

The scaled cluster arm uses exactly the same settings as the initial
probe. There are eight fixed seeds (501–508) per fold, all three size
choices (10, 20, 40), identical fit per arm and no choice-stage labels.
Each budget is a separate first batch. Uniform and the two
farthest-first controls use the same policy code as before.
For each pair, score on the same held-out writers. Report all 120
four-way comparisons, not only the favorable folds.

| Labels | Uniform | Raw farthest | Scaled farthest | Cluster centers | Centers minus uniform |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 10 | 40.95% | 36.66% | 31.72% | 69.19% | +28.24 pp |
| 20 | 56.76% | 50.47% | 45.60% | 78.43% | +21.67 pp |
| 40 | 71.44% | 61.08% | 61.57% | 83.64% | +12.21 pp |

These are development balanced accuracy means. The cluster arm
won 40/40 pairs against **each** control at every budget. At 20
labels it saw all ten categories on every run (uniform saw an
average of 8.475). The five fold means for its gain over uniform
were +23.13, +21.00, +22.78, +21.71 and +19.73 percentage points.
Also compare the 20-label center arm against the same fold/seed's
40-label uniform arm: +7.00 points (37 wins, 0 ties, 3 losses).
This unequal-budget comparison is descriptive,
not a claim that the cost of labeling or fitting is always halved.

This strengthens the result for two handwritten-digit representations
but does not establish independence across problem families, efficacy
on rare categories, or a general leaderboard lead. Wine development
gains were smaller. No model was scored on the official test in this experiment. Do not modify
the product's class-aware default from these results. The clock and
memory cost of selecting by clusters is also a separate quantity.

```sh
# Use the source archive pinned by the writer-fold parser.
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python benchmarks/active-learning/pendigits_first_batch_centers.py /path/to/pendigits.zip
```

[Aggregate records](pendigits-first-batch-centers.json): two identical
replays, 480 fits per run. Linux, CPython 3.12.16, NumPy 2.3.5,
scikit-learn 1.8.0. No raw examples, writer IDs, or model files
are redistributed in this record.
