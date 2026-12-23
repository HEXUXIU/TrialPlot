# Learning the error of a simple forecast, or combining two predictors

**Development only, not SOTA or a change to the rolling product recipe.**
A new hypothesis: if the previous week's same-hour value provides a useful
starting point, train a model to estimate its correction instead of
predicting the entire count. Also test a validation-only convex combination
of two models. Both use the same available history and no additional labels.

Use the same pinned [public Bike Sharing hourly data](BIKE-FORECAST-DEV.md)
and exact 1/24/168-hour lags. Reuse development months May, July and
September 2012, add November 2012 (not an untouched population). For each
month, the last 30 days before the review are reserved for recipe selection,
and the preceding 90 days for training. These are new chronological
splits, not the earlier study's splits. Same eligible times for all
candidates; same product calendar fields (minute of day, weekday, month,
day of month) and past lags. No future weather or same-hour answer components.
All models frozen before the monthly review; observed past labels are
assumed available for rolling one-hour inputs.

## Fixed recipes and an atomic optimization

Base menu: median, standardized Ridge alpha 1, ExtraTrees32 seed 17
(as in the current rolling CLI, but here restricted to 90-day windows).
Extended menu adds HistGradientBoostingRegressor (100 iterations,
31 leaves, learning rate .1, L2=1, no early stopping) and two
residual recipes (ExtraTrees32 and same gradient booster) fit to
y minus the exact 168-hour-lag count. Residual predictions add that
count back. No clipping; no review-based hyperparameter tuning.

Select best base and best added recipe on prior validation MAE,
and compare the best of all six with the base. Separately fit a single
weight w for a convex blend of the base prediction a and added
prediction b, using validation only.

For deviations e_i = y_i−a_i and differences d_i=b_i−a_i,
the blended L1 objective is sum |e_i−w*d_i|. When d_i=0
the term is constant; otherwise it equals
|d_i|·|w−e_i/d_i|. Over w in [0,1], clipping the breakpoints
e_i/d_i to [0,1] only removes constants. A weighted median of the
clipped breakpoints, with weights |d_i|, minimizes the objective.
Computing the sort and cumulative weights requires O(n log n)
time, O(n) storage, no step-size search or model fitting. The
implementation uses binary64 on this bounded dataset, not exact
rational arithmetic for arbitrary magnitudes. 200 seeded integer
validation cases agreed with exhaustive testing of every candidate
breakpoint and both endpoints. No assertion that validation-optimal
weight is future-optimal.

## Measured comparison (MAE in rentals/hour)

| Review month | Fit/validation/review | Base | Best expanded | Validation blend | Blend weight on added |
| --- | --- | ---: | ---: | ---: | ---: |
| May | 2129/712/744 | 41.74 | 40.28 | 39.54 | 0.811 |
| July | 2147/720/744 | 41.59 | 37.84 | 37.42 | 0.831 |
| September | 2160/720/720 | 39.43 | 39.43 | 37.86 | 0.499 |
| November | 2160/660/677 | 44.16 | 39.25 | 39.73 | 0.661 |

Base always chose ExtraTrees; best added always chose direct
histogram gradient boosting, **never either residual recipe**.
The best expanded single recipe was histogram boosting in three
months and ExtraTrees in September. The blend uses both in every
month. The pooled 2,885 distinct review hours have MAE 41.69
base, 39.20 expanded, 38.62 blend, versus 65.44 prior-week naive
reference. Thus the blend improves on the base by 3.07 rentals/hour
(7.37%) and wins in all four months, and beats the expanded selection
in three of four. Its validation MAEs (36.37, 33.53, 28.42, 38.51)
are no worse than the best single model by construction. The
residual hypothesis did not improve validation selection on this
dataset: do not disguise that negative result as success.

Costs: identical unique training/validation answers and unchanged
review inputs, but 6 instead of 3 fitted recipes per fold;
the blend runs two models per prediction and stores both.
24 fits in total, including shared base fits. Two full process
replays (4.907 and 5.131 s) matched exactly. This does not measure
individual inference cost or real hardware service load. The
analytical weight search avoids iterative optimization but does
not erase the extra model cost. Do not declare the blend universally
superior or silently use more computation for the user; an independent
series with frozen protocol is needed. Product defaults unchanged.

## Reproduce

Use the pinned ZIP/hourly CSV from the earlier study, then:

```sh
export PYTHONPATH="$PWD"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python benchmarks/active-learning/bike_residual_dev.py /tmp/bike-hour.csv > /tmp/residual.json
cmp /tmp/residual.json benchmarks/active-learning/bike-residual-dev.json
(cd benchmarks/active-learning && python -m unittest test_bike_residual_dev)
```

Ledger SHA-256
`119653fee8dd86a5949de2dbb92f2b744f6956fde284debf32ec716a551cb7bc`.
Four new tests including weighted-median exhaustive controls,
boundary/constant/invalid cases, chronological partition and review
answer perturbation. All 71 active-learning tests passed.
