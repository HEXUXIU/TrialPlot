# Does the bike forecasting improvement transfer to appliance energy?

**Independent observed series, development result only.** We froze the six
model recipes and analytical validation-L1 mixture from
[the bike experiment](BIKE-RESIDUAL-DEV.md) and repeated the comparison on a
different physical quantity, time scale and collection setting. The result
is materially smaller. Do not infer general superiority or change the
product default from this evidence.

Source: Luis Candanedo (2017), [Appliances Energy Prediction](https://archive.ics.uci.edu/dataset/374/appliances-energy-prediction),
UCI, DOI [10.24432/C5VC8G](https://doi.org/10.24432/C5VC8G), CC BY 4.0.
Appliance energy (Wh) measured at ten-minute intervals in one building.
19,735 distinct labels, 19,735 slots, no missing slots, 18,727 eligible
after the first week. Timestamps are treated as ordered local labels, not
converted to UTC or assigned a timezone. All simultaneous sensor, lighting
and weather data are excluded. Only calendar and exact past target lags
(1, 144, 1008 ten-minute steps) enter any model. Assumption: those past
measurements really arrive before the next prediction; no fixed future
horizon or prediction from unknown future measurements.

## Frozen protocol

The shorter series requires a different chronology. Four adjacent,
nonoverlapping 14-day review blocks beginning March 20, April 3, April
17 and May 1, 2016; each has 45 prior fit days and 14 prior validation
days. Each uses 6,480 fit, 2,016 validation and 2,016 review timestamps.
All six candidates share those labels. No review-based tuning; each
period's models and mixture weight frozen before its review. Later
periods use earlier available observations, so these are not independent
statistical samples. Same code implements selection and prediction for
bike and appliance data. The previous bike ledger is byte-identical
after extracting that shared function.

| Review from | Base MAE Wh | Expanded single MAE Wh | Blend MAE Wh | Added weight |
|---|---:|---:|---:|---:|
| March 20 | 26.293613 | 26.293613 | 26.286197 | 0.398326 |
| April 3 | 32.045496 | 32.045496 | 31.604286 | 0.126643 |
| April 17 | 27.515035 | 27.515035 | 27.391876 | 0.170596 |
| May 1 | 24.916250 | 24.916250 | 24.639902 | 0.409331 |

All four base and expanded selections were standardized Ridge; direct
histogram boosting was the best added recipe every time. Neither weekly
residual recipe won validation on either series. Across 8,064 distinct
review slots, pooled base/expanded MAE 27.692599 Wh, blend 27.480565 Wh
(0.766% lower, four of four blocks), prior-week reference 59.021577 Wh.
Bike had 7.37% lower MAE; no evidence that magnitude transfers.

Cost ledger: equal history and labels, 6 vs 3 candidate fits, 2 stored
predictors and 2 evaluated per prediction for the mixture vs 1 for base.
24 fits total for this run. Two process runs took 8.369 and 8.710 s, with
identical result bytes; this does not measure deployment latency. The
small gain may not justify the additional training and inference cost.
Do not make an automatic product change. No further independent building,
human evaluation, uncertainty estimate, or formal SOTA ranking.

## Reproduce

```sh
curl -fLsS 'https://archive.ics.uci.edu/static/public/374/appliances+energy+prediction.zip' -o /tmp/appliances.zip
unzip -p /tmp/appliances.zip energydata_complete.csv > /tmp/appliances.csv
export PYTHONPATH="$PWD" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python benchmarks/active-learning/appliances_residual_dev.py /tmp/appliances.csv > /tmp/appliances.json
cmp /tmp/appliances.json benchmarks/active-learning/appliances-residual-dev.json
(cd benchmarks/active-learning && python -m unittest test_appliances_residual_dev test_bike_residual_dev)
```

ZIP SHA-256 `2fccf354445d886e7917620b0195db1f3e3e34d5a067a93b844694a4c561255a`.
CSV SHA-256 `2820bf712ad0275cb18b85a05250926100d8e65ebb9f4d2d016ca91ea152a25d`.
Ledger SHA-256 `c2eed9ed1fefd09bdb5be4a98363be1d7d943dc19799930deda1f76ad174cf71`.
