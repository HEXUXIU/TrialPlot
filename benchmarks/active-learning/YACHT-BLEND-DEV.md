# A transfer failure: two-model averaging is not a universal default

The [two-table mix](REGRESSION-BLEND-DEV.md) improved numerical MAE
on two previously inspected development datasets. Freeze the same
equal Ridge/ExtraTrees32 blend and controls on another public,
civilian measurement dataset not used in those studies. This is a
new development transfer test, not a formally sealed final evaluation
or a comparison of agents.

## Source and protocol

Gerritsma, J., Onnink, R., & Versluis, A. (1981).
[Yacht Hydrodynamics](https://archive.ics.uci.edu/dataset/243/yacht%2Bhydrodynamics),
UCI Machine Learning Repository, [DOI 10.24432/C5XG7R](https://doi.org/10.24432/C5XG7R),
CC BY 4.0. The open table describes sailing-yacht experiments, with
308 numerical observations, six inputs and a dimensionless recorded
resistance target. Used strictly as a generic tabular regression
transfer benchmark, not for engineering design. Archive
`https://archive.ics.uci.edu/static/public/243/yacht+hydrodynamics.zip`
SHA-256 `aa52b68f88c4bb552187a53ef4c5753fa178f6a36035a3771c5bc04e078487ac`.

The six predictor columns have 308 unique vectors; exact first-five
tuples yield 22 groups of 14 rows. Use those as geometry proxies,
not separately verified specimen IDs. Five GroupKFold outer splits,
with 238–252 pool and 56–70 review records, share no such tuples.
Seeds 3101–3104; budgets 12,24,48; uniform or representative
centers. Exactly 120 paired cases (20 per cell). Same acquisition
and fixed menu as prior study; no review information enters selection.
Both 3-fold selectors commit their choice from only the acquired
answers before outer prediction. The blend is predefined, one half
Ridge plus one half ExtraTrees, no tuning on the new source.
All four outputs use the same acquired answers. Script was frozen
before any performance score, SHA-256
`ead6c304d89c5489a21c1424e4a29da53d539328332c93a9c47a741d61f24b2d`.

## Outer MAE (dimensionless recorded scale)

|Acquisition|Answers|Median|Ridge|ExtraTrees|Row CV|Group CV|Equal learned|
|---|---:|---:|---:|---:|---:|---:|---:|
|Uniform|12|9.819|8.777|3.595|3.977|3.933|5.851|
|Uniform|24|9.807|8.026|1.772|1.772|1.772|4.496|
|Uniform|48|9.661|7.592|0.949|0.949|0.949|3.886|
|Centers|12|9.479|6.958|5.794|6.508|5.940|6.153|
|Centers|24|9.488|6.475|3.979|3.979|3.979|5.041|
|Centers|48|9.477|6.626|1.834|1.834|1.834|4.010|

Unlike the preceding two-table study, ExtraTrees wins every
cell's mean among the listed methods. The equal blend increases
MAE 2.987 → 4.906 (+64.25%) overall, wins just 4/120 pairs versus
fixed ExtraTrees, and loses on 112/120 versus row CV. Group CV
averages 3.068 (blend wins 6/120). At 48 uniform labels the
blend is more than four times the ExtraTrees error. Average of
each case's observed maximum error is 24.952 for ExtraTrees,
25.489/25.003 for row/group CV, and 28.728 for the blend. No
future guaranteed error bound. This directly rebuts deployment
of a universal fixed blend even though it improved earlier
development cases. Do not choose ExtraTrees universally either.
These are small, correlated datasets and not a formal hypothesis
test. Retain product defaults pending a robust fresh evaluation.

## Resource costs

Both fitted estimators serialized together with uncompressed joblib
as a tuple. Not the full product bundle. Across all 120 cases median
size Ridge 1,201 bytes, ExtraTrees 119,601 bytes, pair 120,563 bytes
(about +0.80% to the tree-only artifact). This may vary with trees
and features. Fit count: fixed ExtraTrees one fit; blend two fits;
CV selector six learned validation fits and at most one final
learned fit, plus median references. Actual fit times not measured.

On 30 prespecified cases (first seed, five folds, three budgets,
two acquisitions), warm Python estimator inference uses one thread,
12 randomized-order paired rounds of three calls per timing, both
one record and the entire outer batch. No deserialization, output
encoding, process startup or network. Milliseconds per warmed call,
medians across rounds and cases:

| Run | Batch | Ridge | ExtraTrees | Blend | Paired blend/tree ratio |
|---|---|---:|---:|---:|---:|
|A (suite co-running)|1|0.257|2.306|2.726|1.167|
|A (suite co-running)|56–70|0.263|2.256|2.637|1.192|
|B (suite finished)|1|0.236|2.126|2.503|1.207|
|B (suite finished)|56–70|0.215|2.006|2.445|1.214|

A and B are separate processes on the same cloud CPU environment,
not different hardware. The wall clock data are inherently variable;
the ratios are measured paired medians, not ratios of the marginal
medians. No latency gain and worse accuracy here. This is not a
whole CLI performance comparison. The cost ledger makes the failed
accuracy/size/latency tradeoff visible instead of labeling it an
optimization.

## Reproduce

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
 python yacht_blend_dev.py yacht.zip --timing timing.json > result.json
python -m unittest test_yacht_blend_dev
```

Two complete model-score, split and size ledgers are byte-identical;
38,257 raw bytes SHA-256
`cf3a8cea905652d5f6a48c459aa0e124badc6b423562aaf415509fabd38b6e3e`,
compressed `yacht-blend-dev.json.gz` SHA-256
`9e29d4ff9a8bb769a408f7fe699ce4c2856b7de8206709456b8e2d06d27fec3a`.
Acquisition hash `eadb74090d5ee5b9d2d53598f0b58e29b8dfeba2c2f441cfca5058b5e2e2bc55`.
Separate actual timing ledgers `yacht-blend-timing-a.json.gz`
SHA-256 `0274f2686cb7672c112f7b65c37b0f84e6455a15d76a5e4ed1b8b4ce2739cffe`
and `yacht-blend-timing-b.json.gz`
SHA-256 `14c5973a2f37f10555abb338b19b2257d1f05bf4ea53683a79be4aa4dd5ee30e`.
Three focused tests including exact pair reload, and 129 active-learning
tests passed. No product change, no SOTA claim.
