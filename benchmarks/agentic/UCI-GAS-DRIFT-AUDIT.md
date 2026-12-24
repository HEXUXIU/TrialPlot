# Research-only candidate: chronological chemical sensor drift

A worthwhile scientific ML task is not only reproducing a
randomly held-out measurement, but preserving performance after the
same instrument drifts over time. The [UCI Gas Sensor Array Drift
Dataset](https://doi.org/10.24432/C5RP6W), Vergara (2012), records
13,910 measurements represented by 128 numeric features from 16
sensors and six answer classes, in ten chronological batches.
See [the source's data and feature description](https://archive.ics.uci.edu/dataset/224/gas%2Bsensor%2Barray%2Bdrift%2Bdataset).
Use only for research: the source page displays CC BY 4.0 but its
description also explicitly excludes commercial use. We have not
resolved this difference, so no commercial-use permission is claimed.
No original rows, fitted weights, or commercial artifacts published.

```sh
curl -fL 'https://archive.ics.uci.edu/static/public/224/gas+sensor+array+drift+dataset.zip' -o gas-drift.zip
python benchmarks/agentic/audit_uci_gas_drift.py gas-drift.zip
```

Archive SHA-256
`91e8f466f202e7a093d657673ce47311c3e90416f7df3057966058961c351fe4`.
Only the ten expected named archive members are read, no path
extraction. Verify all rows have numeric category 1–6 and ordered
feature indices 1–128, finite decimals and finite binary64 conversions.
No batch number, row index or time proxy is added as predictor.
No claim that independent labels or measurements from new physical
devices are represented. The source's extended concentration dataset
describes the same underlying experiment; do not count it separately.

The 128-feature representation (eight per sensor) is too wide for
the current 64-numeric-column local table product. A **predefined
measurement view** from the documented feature order uses only
the first two steady-state features per sensor, 32 values. This is
a projection, not lossless: different time-response features may
contain crucial information. It is not yet a trained recipe or
a product decision. Audit exact decimal and binary64 keys for
both full and projected representations. It is possible for two
distinct decimal values to round to the same binary64 and for a
projection to merge distinct feature vectors; the tests cover both.

## Actual audit

Batch counts: 445, 1,244, 1,586, 161, 197, 2,300, 3,613, 294,
470, 3,600. Batches 3–5 have no records of category 6, so do not
blindly reserve these as evaluation sets for a six-class score.
Across all ten batches, all four representation/key combinations
have 13,910 distinct exact feature vectors, no repeated groups
or conflicting-label groups. That does not prove independence,
nor that the projection preserves model capability.

Proposed rolling chronological windows, as **a separate drift
protocol**, not admitted to the existing IID benchmark registry:

| Final review batch | Fit earlier batches | Fit records | Validation batch | Validation records | Review records |
| --- | --- | ---: | --- | ---: | ---: |
| 8 | 1–6 | 5,933 | 7 | 3,613 | 294 |
| 9 | 1–7 | 9,546 | 8 | 294 | 470 |
| 10 | 1–8 | 9,840 | 9 | 470 | 3,600 |

Every role in every proposed window contains all six recorded
categories (minimum review support 18, 55, 600 respectively).
All three role pairs per window share zero exact vectors under
both key definitions and projections. The zero-based source row
identities, batch fingerprints and role fingerprints are retained
only as hashes/counts in the [audit results](uci-gas-drift-audit.json).
Later windows reuse older measurements from earlier windows;
these are not independent datasets. The true time sequence in
each batch is not known at row granularity. Keep whole batches,
never claim random rows are independent specimens or that
zero exact-key overlap rules out near-duplicates.

No model fitted, no accuracy or report from the original paper
used as a current performance comparison. The IID gate remains
unchanged. If later testing, freeze a temporal, research-only
protocol and explicitly reserve unused future evaluation batches
before tuning; do not call an examined batch a fresh test.
The 32-feature view is an opt-in ablation only. This dataset is
one source family, not three independent tasks or SOTA evidence.

Two independent audit runs produced identical JSON SHA-256
`e6696c72c6af847b66cf6bf79a76799225697b4cd3cf0eac6a5494f29897f2af`.
164 agentic tests passed, including decimal/binary64 edge cases,
projection collision, malformed records and chronological
overlap detection. No source data or code-specific readings
committed.
