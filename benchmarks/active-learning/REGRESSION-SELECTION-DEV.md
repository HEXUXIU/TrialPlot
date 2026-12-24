# Is model selection worth scarce recorded answers?

Development-only experiment, not an agent ranking. The current product
uses a separate validation set to select a recipe. In a new research
project, validation answers may themselves be costly. Can we use just
the acquired answers for choice, re-fit with all of them, and make a
better choice for genuinely different conditions?

## Fixed protocol

Use the same pinned public [acoustic](AIRFOIL-DESIGN-DEV.md) and
[concrete](CONCRETE-REGRESSION-DEV.md) development tables. No new source
or holdout claim. Outer review is five disjoint exact-condition or
exact-ingredient-mixture folds per table. These keys are proxies,
not certified independent experimental runs. Four fixed seeds
2901–2904, budgets 12/24/48 and two blind acquisitions (uniform or
representative centers); 20 paired cases per cell, 240 total.
Each case acquires the exact same records for all comparisons. No
unacquired labels or outer-review features enter recipe selection.

Compare fixed median, Ridge (alpha 1, scaling fit on fit subset) and
ExtraTrees32 (one thread), against ordinary shuffled 3-fold and
whole-group 3-fold selection on the **same acquired answers**.
The latter keeps a group in one fold, refusing fewer than three
groups. Pool the absolute errors across individual out-of-fold
predictions, select the lowest mean (ties in fixed menu order),
then refit on all acquired labels. The selector sees only the
acquired arrays. Outer performance for all three full fits is
computed *after* committing both choices; the best score in hindsight
is an oracle for diagnosis only. It is not a deployable competitor.

Both CV selectors use the same label budget and evaluate nine
candidate/fold pairs (six fits plus three median references), then
one final selected recipe, rather than spend new validation labels.
The experimental ledger contains 4,320 CV evaluations and 720
full-data recipe evaluations including median references (3,360
learned fits total). No equal-runtime claim or LLM run. The numerical
product is unchanged. No new policy chosen by results.

Frozen experiment script SHA-256 before scores:
`f57b7260d418f1504962d58024a4857a9a23be86d17b43fa07906031e238678b`.

## Results: group-disjoint outer MAE (lower is better)

Acoustic dB, each cell 20 matches.

| Acquisition | Answers | Median | Ridge | ExtraTrees | Row CV | Group CV | Oracle |
|---|---:|---:|---:|---:|---:|---:|---:|
|Uniform|12|6.076|5.603|5.502|5.498|5.829|4.984|
|Uniform|24|5.914|4.323|4.923|4.622|4.669|4.323|
|Uniform|48|5.718|4.047|3.984|3.992|4.047|3.908|
|Centers|12|5.809|3.991|4.669|4.041|4.053|3.976|
|Centers|24|5.719|3.952|4.170|3.953|3.937|3.936|
|Centers|48|5.652|3.880|3.738|3.859|3.860|3.702|

Concrete MPa, same matched protocol.

| Acquisition | Answers | Median | Ridge | ExtraTrees | Row CV | Group CV | Oracle |
|---|---:|---:|---:|---:|---:|---:|---:|
|Uniform|12|14.451|11.856|12.127|12.908|12.930|11.156|
|Uniform|24|13.682|10.002|9.970|10.263|10.441|9.474|
|Uniform|48|13.559|9.247|8.157|8.296|8.296|8.148|
|Centers|12|13.825|11.085|11.840|11.561|11.742|10.945|
|Centers|24|13.923|10.316|10.731|10.461|10.463|10.213|
|Centers|48|14.000|9.458|9.338|9.398|9.449|9.123|

Grouped CV eliminates all within-acquired fit/validation group overlap
(row CV shares groups for 719/3,360 acoustic and 192/3,360 concrete
record-evaluations). But it does **not** reliably improve outer error.
On the acoustic 120 pairs row CV wins 19, group CV 14, tie 87;
on concrete row CV wins 19, group CV 17, tie 84. The average across
the equally populated acoustic development cells is 4.328 vs 4.399
dB, concrete 10.481 vs 10.554 MPa. Do not aggregate incompatible
physical units or treat overlapping folds/seeds as independent
statistical evidence.

A particularly clear negative case: with 12 uniform concrete answers,
Ridge has mean 11.856 MPa, whereas row CV has 12.908 and group CV
12.930 despite extra fits. The gap to the impossible oracle (11.156)
documents imperfect recipe selection. Grouped validation is still
the correct *question* for new groups; these results show that a tiny
validation sample does not guarantee a good choice. Both strategies
can lose to simple, predetermined baselines. A future study should
test allocation of validation answers versus fitting answers and
cross-dataset selection on eligible untouched groups, not tune a
recipe from these review tables. No default or SOTA claim.

## Reproduce

Run from this directory with the existing source checksums:

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
 python regression_selection_dev.py airfoil.zip concrete.csv > result.json
python -m unittest test_regression_selection_dev
```

Two complete runs yielded identical bytes. The committed compressed
ledger `regression-selection-dev.json.gz` has SHA-256
`5b96b69780aa6da0b1ba7001aa70fa4afab651d38f056873f97ef78132c6ba0b`;
raw 49,260 bytes SHA-256
`c9daa3435ff978b6df8c7d4beb5056cf251b6a4029bc9fcdbd2faa0aea44c73d`.
All three focused tests and the complete active-learning suite (123)
passed. The ledger records exact split sizes, acquisition hashes,
both selected indices, validation MAEs, and all outer means, not
individual measurements or predictions. This is local development
research, not proof of real-world accuracy, production support, or
a statistically powered SOTA comparison.
