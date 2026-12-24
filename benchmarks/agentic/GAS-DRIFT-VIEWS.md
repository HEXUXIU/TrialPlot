# A gain-invariant sensor view is not a general drift solution

Research only, same [UCI source and restrictions](UCI-GAS-DRIFT-AUDIT.md).
After the weak [fixed-model later review](../../docs/table-time-review.md),
ask whether the relationships between sensors survive a common gain
change better than the original magnitudes. The mathematics is deliberately
simple, not a new learned architecture. For a record, let (x_{sf})
be feature type (f) from sensor (s). Define

```
u[s,f] = x[s,f] / sqrt(sum_s x[s,f]^2)
```

with an all-zero feature-type vector mapped to zero. Divide first by
the maximum absolute value, avoiding avoidable overflow. For any
positive gain common to that feature type across all 16 sensors,
the real-valued unit view is unchanged. This does **not** model
sensor-dependent gain, offsets, chemical response shifts, or changes
in relative concentrations; signs are retained but magnitude
information is lost. This is a mathematical invariance property
of the representation, not proof of drift robustness or losslessness.
Compare raw 128 features; signed log
`sign(x)*log1p(abs(x)/median_fit(abs(x)))` (scale 1 when median zero);
unit shape; and concatenated signed log + unit (256 features).
Each uses training-only StandardScaler. No transductive evaluation
statistics, fit on evaluation rows, or batch index features.

## Fixed development protocol

Predeclared: already-inspected review batches 8 and 9; five seeds
2301–2305; 20 records/class (120) from most recent fitting batch
or pooled previous fitting batches; exactly 15/class (90) from
the preceding validation batch, and entire review batch (294/470).
Use 15/class for both windows because batch 8 contains only 18 records
in its least frequent category. Per seed/window the fitting rows
are identical across all views and learners within each history,
and validation/review rows are identical across both histories.
This is labelled sampling, not active acquisition. For each history
and view fit the same logistic (C=1) and RBF (C=4) recipes as
the previous development experiment. Compare validation-chosen
raw-only menu (4 fits) against validation-chosen expanded menu
(16 fits), fixed tie order, both choices locked before scoring any
review data. Score every fixed recipe for development diagnostics.
Fail rather than dropping transformed cross-role exact collisions;
none observed. No batch 10 read for modelling or score; no claim
that the two examined, related windows are independent tests.

## Measured results

Means of five paired seeds, balanced accuracy (%) on each
already-examined review batch.

| History | View | 8 logistic | 8 RBF | 9 logistic | 9 RBF |
|---|---|---:|---:|---:|---:|
| Recent | Raw | 78.76 | 60.35 | 62.07 | 61.52 |
| Recent | Signed log | 77.29 | 62.32 | 62.93 | 65.15 |
| Recent | Sensor unit | 54.48 | 45.08 | 70.59 | 68.86 |
| Recent | Log + unit | 70.88 | 65.39 | 71.63 | 77.49 |
| Pooled | Raw | 68.84 | 52.49 | 52.79 | 50.18 |
| Pooled | Signed log | 74.41 | 57.39 | 57.40 | 53.25 |
| Pooled | Sensor unit | 43.25 | 43.23 | 48.12 | 49.01 |
| Pooled | Log + unit | 57.43 | 56.96 | 55.43 | 60.84 |

On window 9 the recent log+unit/RBF recipe exceeds recent raw/RBF
by 15.97 points, but the same view and learner on window 8
improves by just 5.04 points; recent raw/logistic is still much
better there. Pure unit normalization in window 8 severely
harms both recent learners. The claimed invariance alone is therefore
not enough to justify dropping magnitude as a default.

| Validation-selected menu | Window 8 | Window 9 |
|---|---:|---:|
| Raw (4 fits) | 80.91% | 62.31% |
| Expanded (16 fits) | 77.31% | 65.79% |
| Expanded − raw | −3.61 pp | +3.48 pp |

Window 8: 2 wins, 2 ties, 1 loss for expansion; window 9: 3 wins,
0 ties, 2 losses. Four times as many fits are not a stable benefit.
These are sampling replications on the same review records,
and the earlier fixed-model scores use different histories,
features and budgets. Do not compare those numbers as direct
gains, do not select a default from the already examined windows,
and do not call this SOTA or a commercial/safety result.
A potential later research step is a separately frozen representation
selection protocol on a distinct source, not continued adaptation
to these two windows or consumption of the last untouched batch merely
to obtain a good score.

## Reproduction

Python/NumPy 2.3.5/scikit-learn 1.8.0. From this directory:

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python gas_drift_views.py gas-drift.zip > replay.json
cmp replay.json gas-drift-views.json
```

Pinned archive, prior exact-key checks, only batch 1–9 members read.
160 fits twice produced byte-identical aggregate ledger and identity
hashes SHA-256
`2d5a2af3df0aa94131d344c0f6ac1adb29b587135644f1dddb167330069db2e0`.
The previous batch-8 study also replayed byte-identically
(`ccc070033134a9283f22f9a5778ebe4f29ce92502b6d78e2f9980c5c7d48b57b`).
173 agentic tests passed, including positive-gain invariance within
floating tolerance, signed/nonzero behavior, extreme-scale unit
normalization, exact collision rejection and reservation of batch 10.
No source measurement rows or fitted weights published.
