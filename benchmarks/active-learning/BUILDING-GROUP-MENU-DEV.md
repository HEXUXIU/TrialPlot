# Model-menu breadth and unseen simulated building shapes

The [previous public trial](../../docs/public-data.md#building-energy-grouped-public-simulation-demonstration)
had systematic overestimation on two reserved base shapes. An extra
model family, validation error and coverage of original geometry
ranges are different resources: improving one need not improve
generalization. We evaluated all twelve base shapes, without changing
production models or the user-approved source/trial contract.

## Fixed development experiment

The pinned UCI Energy Efficiency CSV (source SHA-256
`db44dbe453acd464b5cf65be2fb01a28aa9c5b2630300e65fbe28cde35f5d96f`)
has 768 Ecotect simulation records, 12 exact base-shape groups (64
settings each), eight numeric inputs and two outcomes. This is not
measured building energy or a construction design tool. Both
normalized target snapshots are independently pinned by the existing
public-data executor.

For each of the 12 geometry groups in sorted order, reserve that
complete group for review, the groups four and eight positions later
cyclically for validation, and the other nine for acquisition. All
three partitions are disjoint by shape; every row appears in exactly
one outer review fold. Fit each target separately on 40 or 80 acquired
answers chosen uniformly with seeds 17, 43, 71. Both policies see
exactly the same acquired rows and 128 validation rows, and review
exactly the same 64 rows. There are 144 matched target/fold/seed/budget
cases; repeated seeds/budgets are not independent shapes.

- **Native menu:** median reference, standardized Ridge (alpha 1),
  32-tree ExtraTrees; minimum validation MAE, production tie ordering.
- **Expanded menu:** additionally degree-2 polynomial Ridge
  (standardize before and after expansion) and additive spline Ridge
  (three knots, degree two, linear extrapolation, standardized basis).
  Fixed settings, no target-specific tuning. Validation only selects.
- **Range guard:** an exploratory follow-up after inspecting the initial
  results; on a prediction row outside any acquired predictor's
  min/max, use the native selected model instead of the expanded
  selection. Otherwise use the expanded model. This is not an
  uncertainty interval; in-range does not mean supported.
- **Group crossfit:** another exploratory follow-up on the same data.
  For each candidate recipe, estimate mean per-acquired-group MAE by
  leaving each acquired shape entirely out, using only already acquired
  answers. Average that estimate and the original validation MAE with
  equal weight. Select from the native three or all five recipes with
  this joint score; do not change the labels or review split. No
  additional group-CV label requests.

All candidate fitting and preprocessing use acquired answers only
(crossfit uses subsets). The original review answers enter the metric
calculation only after selection and inference-time range routing.

## Results, mean review MAE (36 matched cases per cell)

| Target | Acquired | Native | Expanded | Range guard | Native/expanded crossfit |
|---|---:|---:|---:|---:|---:|
| Heating | 40 | 4.0331 | 4.7750 | 3.9832 | 3.8853 |
| Heating | 80 | 3.8506 | 5.8132 | 4.2175 | 3.8778 |
| Cooling | 40 | 4.1845 | 4.5307 | 4.3065 | 4.1010 |
| Cooling | 80 | 4.1751 | 5.7040 | 4.4493 | 4.0575 |

The expanded menu made every cell worse: 13 wins, 97 ties, 34 losses
against native across the 144 cases. Heating at 80 answers had one
paired regression of +21.4121 in MAE. Validation-selection flexibility
can worsen extrapolation. The range guard reduced the largest loss
(from 21.4121 to 6.1822) but still worsened three out of four mean cells.
It used native prediction for 21.33/64 rows on average even before
considering whether the selected models differed. It had 9 wins,
121 ties, 14 losses.

Group crossfit selected exactly the same model from the three- and
five-member menus in all 144 cases. It modestly lowered three cell
means, worsened one, and had 13 wins, 122 ties, 9 losses compared with
native. It reduced the mean absolute signed shape error in three
cells, but one individual cooling/40 case still worsened by 3.6757 MAE.
These are follow-up development results on an already inspected data
source, not confirmatory improvements.

## Cost ledger and decision

Native selection performs 3 fits per case, 432 overall. Expanded uses
5 fits per case, 720 overall. All 144 crossfit runs had nine acquired
shapes; the measured five-candidate comparison used 50 fits per case,
7,200 overall. A three-candidate-only crossfit would require 30 fits
per case (4,320 overall); its wall-clock cost was not separately
measured. On this CPU run, native median fit-plus-validation time per
cell was 25.5–36.8 ms, the two extra recipes added 6.9–9.7 ms, and the
five-candidate crossfit took 250.1–270.4 ms. These are diagnostic
wall-clock medians, not interleaved timing benchmarks or service
latencies. No new answer cost was observed; only existing data were
used, and additional compute is not free.

**Decision:** no default change. Quadratic/spline expansion is rejected;
range bounds can help identify extrapolation but do not justify silent
model switching. Crossfit deserves independent grouped-dataset testing
before consideration, especially because gains here are small relative
to extra fits. Report systematic error and preserve the person's
evaluation goal rather than selecting a larger menu by validation
score alone. No claim of SOTA, field reliability or independent
external validity.

## Reproduce

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=. \
  python benchmarks/active-learning/building_group_menu.py --source /path/to/pinned-energy.csv
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=. \
  python benchmarks/active-learning/building_group_crossfit.py --source /path/to/pinned-energy.csv
```

[Complete compact paired receipt](building-group-menu-development.json),
SHA-256 `c40ca01081671e106b4f9dcb3b6920810b823c9d662f5af47534b72b9b71ab17`.
All 144 cases include choices, split identity, metrics, validation and
crossfit scores, acquisition fingerprints and fit counts/times. The
scripts emit full precision; receipt metrics are rounded to eight
decimal places and timing to microseconds. The initial unguarded and
follow-up guarded runs reproduced all base/expanded scores and
validation records exactly (excluding timing). The crossfit baseline
matched the original native scores in all 144 cases. Tests explicitly
change review answers without changing choices or predictions, verify
complete disjoint outer review coverage, and verify exact guard
fallback against only acquired bounds.

A second complete crossfit run reproduced all 144 full-precision
non-timing records exactly. All 149 active-learning benchmark tests
passed, including six tests specific to these two probes.
