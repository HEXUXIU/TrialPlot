# Does training add value beyond simple historical rules?

The [later-record appliance check](../../docs/forecast-preparation.md)
found a case where copying the previous measurement yielded lower
mean absolute error than the selected Ridge model. This is worth
treating as a model-design option, rather than blindly adding more
learned predictors. We reran the earlier **development** periods
on both UCI series with a frozen menu of four rules.

* No-fit menu: last observation, same time one day earlier, same
  time one week earlier, or median of those three exact observations.
* Base fitted menu: median of training targets, standardized Ridge,
  ExtraTrees32, unchanged from the earlier study.
* Expanded selection: choose the best of the rules and fitted
  recipes using unrounded validation MAE, preferring rules on ties.
* Blend: use the validation-only analytical L1 weighted median
  from [the previous derivation](BIKE-RESIDUAL-DEV.md) to fit one
  convex weight between the best fitted recipe and best rule.
  It is a choice of two predictors, not selection using review answers.

Exact same eligible data, fixed training/validation/review windows,
calendar and historical features as the prior [bike](BIKE-RESIDUAL-DEV.md)
and [appliance](APPLIANCES-RESIDUAL-DEV.md) experiments. Same available
rolling targets; no future data or weather. The two development
series are already used in earlier experiments and are not a new
untouched confirmatory set. All eight base choices, validation
scores and review scores reproduce the previous results exactly.

## Results

Pooled MAE in each series' native unit; RMSE pools squared error
over records rather than averaging per-block RMSE.

| Series | Review records | Best rule | Base | Expanded choice | Rule+base blend |
|---|---:|---:|---:|---:|---:|
| Appliances (Wh), MAE | 8,064 | 27.0027 | 27.6926 | 27.1476 | 26.4953 |
| Appliances, RMSE | 8,064 | 68.8730 | 63.8123 | 66.3619 | 65.2411 |
| Bike (rentals), MAE | 2,885 | 53.6347 | 41.6926 | 41.6926 | 41.7863 |
| Bike, RMSE | 2,885 | 91.6764 | 63.8601 | 63.8601 | 64.1517 |

Appliance best rule was always last observation. Its blend with
Ridge reduces pooled MAE by 4.32% and wins every block against
the base; the earlier two-trained-model blend reduced MAE just
0.766% on these same blocks. The new blend also exceeds base RMSE
by 2.24%; not a Pareto improvement if large errors matter.
Expanded single-recipe selection chooses last observation in
two blocks and Ridge in two, reducing MAE 1.97% overall. The
rule-only path needs no model fitting; selection among rules still
uses actual validation answers. It improves pooled MAE 2.49%
but loses the RMSE comparison.

Bike best rule was median-of-three in three blocks, prior week
in one. Expanded selection always chooses ExtraTrees; mixture
weights 0, 0.0224, 0.0998, 0. In September the blend worsens MAE
(39.4345 to 39.8738); overall MAE worsens 0.225%. The earlier
two-fitted-model blend was much better (38.6186), but added
training and inference cost. **Do not universally prefer one
method, or silently change what error the researcher cares about.**

## Cost ledger

Four rules have no trained coefficients and use already supplied
lag values. The mixture needs one fitted predictor, one rule and
one scalar weight, compared with two fitted predictors for the
earlier extended blend. The validation-only expanded menu uses
three fits per block, not six; selected rule would require no
learned estimator at inference. Rule-only selection requires
zero fits. These are recipe counts, not measured service
latency, memory or an acceleration claim. There were 24 actual
fits (shared by all comparisons) across the eight blocks. Two
process runs took 6.355 and 5.778 s and produced identical bytes.
No product defaults change. Further untouched series and clear
owner-defined objective are required before a general recommendation.

## Reproduce

Use the pinned original CSVs described in the previous studies:

```sh
export PYTHONPATH="$PWD" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python benchmarks/active-learning/forecast_rule_dev.py /tmp/bike-hour.csv /tmp/appliances.csv > /tmp/rules.json
cmp /tmp/rules.json benchmarks/active-learning/forecast-rule-dev.json
(cd benchmarks/active-learning && python -m unittest test_forecast_rule_dev)
```

Ledger SHA-256:
`b29d641a8c1774d17e2793158c968daca844626acd95e8340ed0a8ca19bb6d70`.
Three new tests of exact direct rules/median, ties/unrounded
selection and invariance to held-out target changes. All 77
active-learning tests passed.
