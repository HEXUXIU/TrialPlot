# APSFailure: dropping incomplete rows changes the task

[Scania CV AB / UCI APS Failure](https://archive.ics.uci.edu/dataset/421/aps%2Bfailure%2Bat%2Bscania%2Btrucks),
DOI [10.24432/C51S51](https://doi.org/10.24432/C51S51), defines missing
values as `na`. The UCI license field says CC BY 4.0; the accompanying
description includes the original GPL-3.0-or-later notice, and the
[OpenML task's dataset](https://www.openml.org/d/41138) is declared
CC0 in the metadata. This audit does not resolve those declarations
or redistribute any data rows.

The [OpenML task 168868](https://www.openml.org/t/168868) ARFF matches
the UCI training file followed by the UCI test file, with the same
column order and labels. All numeric spellings match exactly as
decimals, and `?` corresponds to `na`, never to zero. The ARFF matches
the OpenML metadata MD5. The 10 OpenML folds are complete and disjoint
by row ID, but that alone does not isolate vehicles or time periods.

| Original source part | All rows | Missing predictor cells | Complete rows | Positive rows remaining if incomplete rows are dropped |
| --- | ---: | ---: | ---: | ---: |
| Training | 60,000 | 850,015 | 591 (0.99%) | 76 of 1,000 |
| Test | 16,000 | 228,680 | 165 (1.03%) | 30 of 375 |

The training positive share changes from **1.67%** to **12.86%** if
only complete rows are kept; 169 of 170 predictors have missing values
in the original training set. These counts do not identify the cause
of the missingness, but they rule out treating complete-case filtering
as a faithful replacement for the full benchmark.

A command-line smoke check on the first source training record
refused `na` before any split (exit 2, no result), as the current
numeric importer requires finite numbers. Do not silently fill with
zero or drop rows to force training. A future candidate recipe must
document what absence means, fit any fill values inside each training
fold, preserve absent-value handling in the exported model, and test
it under frozen evaluation. No model fit or score is reported here;
this is not enough to admit the task to confirmation.

```sh
curl -fL https://www.openml.org/data/v1/download/19335511/APSFailure.arff -o aps.arff
curl -fL https://www.openml.org/api_splits/get/168868/Task_168868_splits.arff -o folds.arff
curl -fL 'https://archive.ics.uci.edu/static/public/421/aps+failure+at+scania+trucks.zip' -o uci.zip
python benchmarks/agentic/audit_openml_aps.py aps.arff folds.arff uci.zip
```

Two executions reproduced the [aggregate audit](openml-aps-audit.json)
byte-for-byte. All 102 benchmark-tool tests passed.

For a separate controlled example of why transferred missingness matters,
see the [synthetic missingness-shift probe](MISSINGNESS-SHIFT-PROBE.md).
That probe never reads or fits APSFailure.
