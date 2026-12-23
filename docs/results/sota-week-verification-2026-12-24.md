# SOTA-week verification, December 24 (Taipei)

## 00:15 checkpoint: numerical target preparation

The newly separate `check-numeric-target` CLI parses finite numeric
targets/features, keeps named specimen/configuration groups together,
and reports a proposed split and fingerprints. It reads all rows to
validate types, but uses no target values to decide partitions. It
does not import the numerical/training stack or start training.
Column roles must be explicit; the second numerical outcome cannot
silently become an input. Exact repeated vectors are refused rather
than deleted, because repeated measurements can represent legitimate
noise. No implicit fallback to row splitting.

Using the pinned public UCI Energy Efficiency archive from the
[development probe](../../benchmarks/active-learning/ENERGY-REGRESSION-DEV.md),
generated a temporary CSV of all 768 rows with eight named X columns,
Y1 and Y2, and the geometry grouping derived from X1–X5. Exact
CSV SHA-256 `3a267dba9f4cf6e5846c050a86b41b30d5e65011efa4001f3cd15444b2e10aa6`.
Explicitly selecting Y1 and X1–X8 excluded Y2. The groups were split
8/2/2 (512/128/128 rows); no geometry group was shared. The split
fingerprint was
`e6109d51542b993ae1545a2cfe2641e5190167f690e3c673b1f38bc6f99094a7`.
No numerical outcome or group name appeared in the report.

Seven preparation tests and five light CLI tests passed. Cases include
target-invariant split, group disjointness, duplicate signed zero,
nonfinite and missing values, invalid column roles, infeasible group
sizes and no machine-learning imports or socket access. Default
classification preflight on the fictional parcel table was byte-identical
to parent commit `3e486e99`. A wheel installed into a fresh Linux
venv using local dependencies, imported outside the checkout with
Python socket events denied, produced exactly the same 768-row draft
as the source CLI. Wheel SHA-256:
`8ec4799d76e7d1cd000dea1a6ba93b648239d3113bbdeae10f5e78c226bde310`.
This is preparation only, not regression model fitting/export,
independent production validation, or a SOTA claim.
