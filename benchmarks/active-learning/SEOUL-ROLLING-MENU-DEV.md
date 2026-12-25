# A smaller one-step forecasting model, with an explicit cost ledger

Development experiment, December 25, 2026. Same reviewed UCI Seoul Bike
Sharing Demand historical counts ([source and conversion](../../docs/public-data.md#historical-hourly-rental-counts-a-separate-rolling-forecast)).
Derived CSV SHA-256: `626385db0b8c1d1b6481f80f0dc98c872513416612733bfdfe2c4082c142a8ab`.
The development prefix ends before October 1; the previously inspected
October–November review is not scored or used for features or selection.
This is **one reused dataset**, not four independent datasets.

## Fixed protocol

Before the first run, the script fixed four expanding training windows,
with the month immediately preceding the review reserved for validation.
It uses precisely the shipped four civil-calendar fields and earlier
observed counts at 1, 24 and 168 hours. No weather, operation schedule,
new observations, or future labels are added to input features. Earlier
review answers are permitted in subsequent rolling inputs only under the
same timely-observation assumption as the product. No multi-step claim.

Compare the existing three-model menu (median, standardized Ridge,
ExtraTrees32) to the same menu plus two histogram-gradient-boosting
recipes, a residual recipe and a log-target recipe. Residual and log
recipes add deterministic cyclic transformations and lag differences.
Residual target is the change from the last observed hour, modeled with
absolute-error loss; restore the level by adding the last count and
clipping at zero. All 100-iteration histogram candidates have early
stopping disabled and fixed hyperparameters; no extra hyperparameter
search, no refit on validation. Select minimum validation MAE separately
for each menu. Only its selected model sees review predictors. Both menus
have identical historical fit/validation/review counts.

| Review month | Fit / validation / review | Existing MAE | Expanded MAE |
|---|---:|---:|---:|
| March | 1320 / 672 / 744 | 174.95 | 103.68 |
| May | 2736 / 720 / 744 | 252.18 | 157.52 |
| July | 4200 / 720 / 744 | 119.39 | 92.28 |
| September | 5664 / 744 / 720 | 117.07 | 91.36 |
| Unweighted mean | | 165.90 | 111.21 |

All four existing selections were ExtraTrees32; all four expanded
selections were the residual absolute-loss histogram model. Mean
MAE decreased by **32.96%**, and RMSE and maximum absolute error also
decreased in each of these development windows. The May and September
reviews included 24 and 96 zero counts; mean absolute error on those
records decreased from 127.50 to 92.72 and 112.39 to 43.78, respectively.
There are no zeros in the March/July reviews; a zero-subgroup score is
undefined, not zero.

## Tradeoffs and repeatability

- Same input information and label counts, but the expanded menu fits
  seven rather than three recipes (28 versus 12 total fits). First
  Python 3.12 run summed fit-only time: 1.253 vs 4.895 seconds; repeat
  1.110 vs 4.818 seconds. This is more model-search work, not a free speedup.
- Selected compressed joblib **estimator only** sizes: existing
  1,181,537–5,086,715 bytes vs residual 136,599–147,807 bytes.
  Each paired estimator is 8.65–34.41 times smaller. The residual
  feature/level restoration code is shared source and not in those
  serialized byte counts; these are not full product bundles.
- Selected batch prediction timing for the first run:
  4.61/4.76, 5.53/4.38, 8.57/4.78, 9.20/6.74 ms (existing/expanded).
  Single batches, timing includes feature transformations; no stable
  latency or CPU-utilization claim.
- Two Python 3.12/sklearn 1.8.0 runs agree exactly on all non-timing
  fields. Python 3.10/sklearn 1.7.2 independently reproduced all
  four expanded-model prediction byte hashes and review metrics;
  library versions and serialized sizes are recorded separately.
- The small tests cover causal lags including a changed current answer,
  chronological partition boundaries, exact agreement of the base
  menu with the existing product, review-label invariance, and invalid
  inputs/zero subgroup bookkeeping. Five pass in each Python version.

Run the pinned source conversion from the public-data documentation, then:

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=. \
  python benchmarks/active-learning/seoul_rolling_menu_dev.py /path/to/derived.csv
```

The [three measured receipts](seoul-rolling-menu-dev.json) contain all
validation scores, selected review scores, lag references, model bytes,
and timings. No individual records or fitted models are included.
This is promising local development evidence, **not a SOTA evaluation**.
A prior experiment on a different bike series did not establish a general
residual advantage. Do not activate a product default based on these
already observed results. Next evaluate independent predeclared series
and compare against a simple residual-only menu with less search cost.
