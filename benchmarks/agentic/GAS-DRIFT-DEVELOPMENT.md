# When more history is not better

**Research only.** This is one chronological development window of
the [UCI Gas Sensor Array Drift Dataset](https://doi.org/10.24432/C5RP6W).
The [source audit](UCI-GAS-DRIFT-AUDIT.md) explains the unresolved
research-only versus CC BY 4.0 terms; no commercial use or deployment
is claimed. No source rows or trained models are included. This is
not a detector for use in safety-critical settings.

## Frozen comparison

Before fitting: five seeds 2101–2105; 20 labelled records per class
(120 total) sampled without replacement from batch 1 (early), batch 6
(recent) or batches 1–6 (pooled), with the **same** 30 records per class
(180 total) from batch 7 for validation within each seed. All 294 batch-8
records are the development review. This is a class-stratified sampling
study with access to class labels, not a simulation of discovering
unknown labels or a measured annotation cost. Training counts match,
not necessarily concentrations or acquisition conditions. No batch
index or row number is a predictor. Compare 128 measured features
with the predetermined 32 steady-state measurements, keeping identical
rows per history, and train-only standardization followed by logistic
regression (C=1) or RBF SVC (C=4). No tuning beyond this 12-fit menu.
For each seed freeze the validation winner before scoring batch 8;
also score all fixed recipes for diagnostic comparison. Ties follow
the declared menu order. Batches 9 and 10 are not loaded into the
model experiment and remain unscored; do not mistake batch 8 for a
fresh test in subsequent tuning.

## Results

Mean balanced accuracy (%) across five paired seeds:

| History | View | Learner | Batch 7 validation | Batch 8 development review |
|---|---|---|---:|---:|
| Early | Full | Logistic | 40.11 | 34.71 |
| Early | Full | RBF | 28.00 | 31.23 |
| Early | Steady | Logistic | 37.56 | 36.63 |
| Early | Steady | RBF | 38.67 | 33.00 |
| Recent | Full | Logistic | 79.22 | 77.65 |
| Recent | Full | RBF | 74.22 | 63.62 |
| Recent | Steady | Logistic | 67.44 | 54.90 |
| Recent | Steady | RBF | 54.89 | 31.63 |
| Pooled | Full | Logistic | 83.00 | 64.37 |
| Pooled | Full | RBF | 75.44 | 60.31 |
| Pooled | Steady | Logistic | 73.78 | 48.01 |
| Pooled | Steady | RBF | 61.78 | 30.15 |

Recent/full/logistic exceeds early/full/logistic by 42.94 percentage
points, and pooled/full/logistic by 13.28 points (four of five seeds).
The validation selector chooses pooled/full/logistic four times and
recent/full/logistic once, averaging **67.50%** on batch 8, versus
**77.65%** for fixed recent/full/logistic. The latter is a diagnostic
observation on this examined window, not a newly validated selection
rule. A larger menu or a more accurate validation score need not
transfer across a changing physical data distribution. The 32-feature
view also loses 22.75 points for the recent/logistic recipe. Reducing
storage or input width is not a free optimization.

Five seeds reuse the same review batch: they quantify sampling
variation, not five independent temporal tests. No causal attribution
to time alone, new-device claim, general algorithm superiority or
SOTA inference. Use the result to motivate explicit chronological
data roles and an owner-visible comparison before training, not
automatically discarding history or temporal features. A subsequent
experiment should predeclare choices before using another batch.

## Reproduction

From this directory, with Python, NumPy 2.3.5, scikit-learn 1.8.0:

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python gas_drift_development.py gas-drift.zip > replay.json
cmp replay.json gas-drift-development.json
```

Archive hash pinned by the audit; loads only batches 1–8 and refuses
exact duplicate vectors in either representation. Two fresh runs
of all 60 fits produced byte-identical aggregate/identity-hash ledger
SHA-256 `ccc070033134a9283f22f9a5778ebe4f29ce92502b6d78e2f9980c5c7d48b57b`.
168 agentic tests passed, including matched sample budget, insufficient
classes, balanced scoring and train-only scaling. No new formal IID
benchmark admission, no new default or product change.
