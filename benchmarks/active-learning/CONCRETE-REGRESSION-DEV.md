# Concrete strength: repeated observations and new mixtures

**Development only.** A second scientific numerical-prediction case,
not a held-back benchmark, an Agent comparison, a construction
specification, or evidence of general SOTA. No product default changes.

Data: I-Cheng Yeh (1998), [Concrete Compressive Strength, UCI Machine
Learning Repository](https://archive.ics.uci.edu/dataset/165/concrete%20compressive%20strength),
[DOI 10.24432/C5PK67](https://doi.org/10.24432/C5PK67), CC BY 4.0.
UCI's public CSV has seven ingredient quantities, age in days, and
the reported strength in MPa. We use the CSV as delivered, rather
than correcting or merging its rows. Identical first-seven values
define 427 **exact recorded ingredient vectors**; these are not
verified specimen, laboratory, or batch IDs.

## A constraint no optimizer can solve by fitting harder

The 1,030 records contain 992 distinct full measurement vectors.
Nineteen vectors repeat across 57 records (38 excess records);
nine repeated vectors have different recorded strengths. The
largest same-vector difference is 33 MPa. For two answers
\(a,b\) at the exact same input and any deterministic prediction
\(p\), the triangle inequality gives
\(\max(|p-a|,|p-b|)\ge|a-b|/2\).
Thus no deterministic predictor from these rounded measurements
alone can have a worst error below **16.5 MPa on these recorded
examples**. This is not a bound for a future population. Additional
measurements, different targets, or explicitly modeling repeat
variation could change the task. Labels may vary for legitimate
reasons; this does not identify erroneous records.

On the observed table, the minimum sum of absolute errors from
the repeated-input groups alone is 87.19 MPa (one median prediction
per identical vector), giving a full-table empirical MAE lower
bound of 0.084650 MPa if every other vector were fitted perfectly.
This is a descriptive mathematical floor, not achievable expected
test accuracy. The current product `check-numeric-target` correctly
refused the original source at line 79 with "repeated measurements
need clarification", rather than deleting records. The development
probe deliberately keeps every record and scores repeated observations
separately; it is not an implicit override of the product guard.

## Matched acquisition budget

Two objectives: five shuffled row folds, and five folds holding
out whole exact ingredient vectors. Each has 824 candidate records
and 206 review records. Across the row folds, 776 of the 1,030
review records have an ingredient vector in the candidate pool;
53 have all eight recorded input values in the pool. The mixture
folds have neither shared ingredient nor exact full input vectors.
They still cannot establish independent source batches.

Eight seeds 1001–1008, 12/24/48 acquired records, three policies:
uniform (common seeded permutation), cluster centers (standardize
only pool inputs), and mixture-balanced (round robin over ingredient
vectors in the same permutation). No acquisition reads target
values. All acquired records count separately, including repeats
if selected; no human label prices or costs were collected. Fit
fixed median, standardized Ridge alpha 1, ExtraTrees32 (one
thread) to each acquired set. No tuning or ranking of recipes
on review. Metrics are row-weighted within each fold, then
averaged equally over fold/seed cases. The full ledger has
240 paired cases / 720 acquired sets / 1,440 fitted regressors
plus 720 median references, with MAE and RMSE for each.

### New-mixture MAE (MPa, smaller is better)

| Acquired | Ridge uniform / centers / balanced | ExtraTrees uniform / centers / balanced |
| ---: | ---: | ---: |
| 12 | 12.18 / 10.80 / 12.04 | 11.19 / 11.79 / 11.20 |
| 24 | 10.16 / 10.01 / 10.24 | 9.27 / 10.73 / 9.38 |
| 48 | 9.10 / 9.54 / 9.06 | 7.54 / 9.53 / 7.63 |

At 12 records, center selection improves Ridge by 1.38 MPa on
average (26/40 cases), but worsens the tree recipe by 0.61 MPa
(30/40 cases). At 48 records, center-selected trees lose to
uniform in 38/40 cases, despite seeing more ingredient vectors
on average (45.45 vs 43.18). Balancing gives 48 distinct vectors
but does not reliably improve either recipe. With 12 records,
balanced and uniform actually coincide in many cases (28/40
score ties for each of the two recipes). Coverage alone is not
a universal objective for reducing prediction error. The
shuffled-row results repeat the tradeoff: at 48 records tree
MAE 7.82 uniform vs 9.16 centers and 7.93 balanced.
Do not infer that new-mixture prediction is necessarily harder
or easier than row prediction from these separate folds; they
contain different training/review membership.

## Reproduce

```sh
curl -fL 'https://archive.ics.uci.edu/static/public/165/data.csv' -o /tmp/concrete.csv
cd benchmarks/active-learning
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python concrete_regression_dev.py /tmp/concrete.csv > /tmp/concrete-result.json
```

Source SHA-256 `8d4b15b6fc68cd932d745cbd663d5ceae66dd54422e99c1e4865f2936ab7e2af`
is checked before parsing. [Exact rounded result ledger](concrete-regression-dev.json)
SHA-256 `85e0537cf8f0a060309bee5910e62b9db2f2adf6b75aa99650bf4af5d66769f9`.
Two full executions, 29.261 s and 33.311 s, gave byte-identical
ledgers including query fingerprint; not a speed comparison.
All 55 active-learning tests passed with the repository root
on PYTHONPATH, including three new tests (median/range floor,
review target independence and pinned source rejection).
The raw source is not included. This public source is now
development data and cannot enter the untouched final leaderboard.
