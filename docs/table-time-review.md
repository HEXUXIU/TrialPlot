# Will the model work on the next batch?

If observations change with the season, instrument, experiment or
production batch, a randomly mixed evaluation may answer a different
question from the one you care about. Ask the person which batches
really came first and whether readings belong to the same specimen.
Do not infer dates from file order or column names. The coordinator
can check a proposed division with no training or file writes.

Example with fictional batch names, in **owner-confirmed** chronological
order:

```sh
agentic-automl check-table-time --csv measurements.csv --target category \
  --feature-column reading_a --feature-column reading_b \
  --batch-column experiment --batch winter --batch spring --batch summer \
  --group-column specimen
```

Winter is proposed for fitting, spring to choose the model, and
summer is kept for a later review. If there are more than three batches,
all except the final two belong to the proposed fitting pool. The
command does not choose a label budget, start training, fit a scaler,
or consume a review score. The actual chronology must still be confirmed
by the person who knows how the measurements were collected. The existing
random/grouped classifier does **not** consume this proposal; a
chronological classification runner remains a research/development task.

This check supports an explicitly named finite numeric view (1–64
columns), up to 20,000 records, 2–32 recorded categories, 3–256
named batches. It refuses unnamed/missing batches, missing answers,
nonfinite measurements, and conflicting column roles. An optional
sample group is excluded from the measurement view. All other columns
not explicitly chosen are ignored by this check, not judged as useful
or irrelevant. The order of the named measurements also matters.
Batch names, answer names and raw sample IDs/values are absent from
the output; aggregate counts and fingerprints may still be sensitive.
Min support is the smallest *present* category count; missing categories
are counted separately. Repeated measurements or any same input/group
across roles and missing categories in any role return a report with
`needs_review` and exit code 2, not silent deletion or random fallback.
Different inputs are not proof of independent specimens. No claim
about consistency of units, label correctness, distribution shift,
or suitability for real-world decisions is made.

## Actual research preparation

The [research-only gas sensor audit](../benchmarks/agentic/UCI-GAS-DRIFT-AUDIT.md)
and [development comparison](../benchmarks/agentic/GAS-DRIFT-DEVELOPMENT.md)
motivate this experience. For a local-only replay, the archived dataset's
first eight batches were converted to a CSV with columns `batch,category`
plus the documented 32 steady-state measurements (1-based indexes
1,2,9,10,...,121,122 named m1,m2,...). Each source record retained its
order and exact supplied decimal spelling. The explicit batch list 1–8
proposed counts 5,933/3,613/294, all six categories in each role, zero
exact cross-role measurements, no within-role repeats. Batch 3–5
separately lack one class; the fitting pool as a whole covers all six.
No specimen identifier supplied; sample overlap not assessed.
Full 128-feature representation not supported by this checker, and
projection is not lossless. No original rows or fitted weights
published. Source's research-only restriction retained; no commercial
permission or safety-use claim.

CSV fingerprint: `5fe3cfa6602a1c52006c9d9080a23333b45e3bae551f7d41c74b4226c4bec5be`.
Two fresh CLI invocations produced identical reports, SHA-256
`643c5bfa832575d9287060c4b18d6f8dd57a490b2babc3883f56db216eec704d`.
This result is data preparation only, not new model performance.
