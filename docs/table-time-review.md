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

## Review a specific trial before any fitting

If the check has no exact issues and the person wants to proceed with
a proposal, save the same check JSON locally (e.g.
`check-table-time ... > audit.json`). Specify how much older material
to use, rather than implicitly choosing between old and new examples.
The draft repeats the exact audited choices; a changed CSV, column,
batch order or audit stops the proposal. For the example above:

```sh
agentic-automl draft-table-time --csv measurements.csv --audit audit.json \
  --target category --feature-column reading_a --feature-column reading_b \
  --batch-column experiment --batch winter --batch spring --batch summer \
  --group-column specimen --fit-history all \
  --fit-per-category 20 --validation-per-category 10 > draft.json
```

With at least four ordered batches, `--fit-history latest` instead
limits fitting to the last batch **before** the validation batch.
With only three batches the two choices coincide. For a given seed,
history changes only the fitting selection; validation samples and the
complete final review batch are identical. Sampling uses existing
recorded answers, not a simulated or actual request for new labels.
The fitting and validation minimums are eight and two distinct
records per category respectively; the reserved last batch must
have at least two records in every category. If the requested scope
does not supply the counts, the command stops. It doesn't silently
change the history, sample count, or order. Unused records stay in
the local file. The draft's local settings contain user-supplied
column and batch names: review before sharing. No answer values or
sample IDs are returned. The local draft replay checks the entire
audit, role identities, exact sample counts and settings.
No training or model export command consumes this draft yet.

### Actual draft replay (research-only)

With the same 32-feature sensor CSV and the audited batch order 1–8,
two drafts use seed 2101 and 20 fitting / 30 validation measurements
per category. Both plan 120 fitting, 180 validation and all 294
batch-8 review records. The all-history choice uses 8,21,35,6,5,45
records from batches 1–6. The latest choice uses 120 from batch 6.
Both retain precisely the same validation and review record indices,
5,813 earlier and 3,433 validation records remain unused in each.
This is not the identical sampling algorithm from the previous
research comparison, nor a new score. Two fresh CLI draft invocations
per history returned identical JSON; exact audit bytes were unchanged
by the refactor, and internal draft replay recovered both partitions.
Report SHA-256: all
`95b513b2de34d9970cf00cf63e961cfb77b83cba8669e35314e69fb09a4602fd`;
latest `d6b874d23fe30b5cf73e6176609cd63b055181a3a1f32c499ee641b2322ef0a0`.
30 targeted and nearby regression tests passed, including the
no-ML-import/no-socket/no-file-write draft check, insufficient latest
history, modified audit and modified saved draft. No public source
records, models, or claim of SOTA.
