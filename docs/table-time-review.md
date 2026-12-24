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
random/grouped classifier does **not** consume this proposal; use the
separate chronological runner described below.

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
Only the separate, explicitly confirmed run below consumes this draft.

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

## Start only the agreed trial

After the person confirms the exact reviewed draft, use a new output
folder:

```sh
agentic-automl run-table-time --csv measurements.csv --draft draft.json \
  --output runs/first-chronological --confirm-draft
agentic-automl predict-table-time --csv later-measurements.csv \
  --bundle runs/first-chronological --trust-local-model
```

The prediction CSV must contain exactly the same ordered measurement
columns, no batch, answer or sample identifiers. The draft never starts
training. The run refuses changes to the CSV, choices, or partitions,
and does not overwrite an existing output. It uses the two fixed
recipes: train-only standardization with logistic regression (C=1,
max 4,000 iterations, tolerance 1e-6), or RBF SVC (C=4, gamma scale,
max 20,000 iterations). One CPU thread; fits that fail convergence
are recorded as skipped, not retried. At most 4,000 fitting records
in total; measurements with absolute value over 1e100 are refused
instead of silently rescaled or clipped. Validation balanced accuracy
chooses the recipe, ties favor logistic. The entire specified final
batch is scored only after that choice; no review-driven retry or
refit. A single-category constant reference uses the first category
of the ordered training categories (the selected fitting counts
are equal per category). The report gives category-level support and
hits. No automatic criterion for deciding whether a model is useful
is imposed. Numerical overflow, changed files or a failed fit must
not silently produce a successful export.

The folder contains `report.json`, `split.npz` (zero-based original
CSV data record indices), `table-time-model.joblib`, and
`table-time-manifest.json`. The latter two suffice for prediction
in the matching local runtime. The manifest fingerprints the exact
model file and checks dependency versions before the trusted model
is loaded. Joblib can execute arbitrary code; a fingerprint is
not proof of trust. Review the draft/report for private column and
batch names, and the model/manifest for answer names and potentially
retained fitting examples. No upload or public deployment. Prediction
alone is not an independent evaluation; use the separate later-batch
review below for a recorded new chronological batch.

### Real research-only development replay

Use the two previous saved drafts of the same 32-feature sensor CSV
(120 fitting, 180 validation, 294 batch-8 review; no batch 9 or 10 model
scoring). Both select logistic regression. On this deliberately reused
development window, validation balanced accuracy 66.67% for all-history,
68.33% for latest; review 33.71% and 52.63% respectively (65/294 and
109/294 correct). This is one seed, not a claim that latest is universally
better. The different sample selection compared with the earlier
five-seed investigation is documented above. These weak results are
additional evidence against treating the model as a reliable instrument.
No automatic choice to discard earlier data.

Two fresh CLI runs per draft produced all four export files
byte-identically. Reloaded copies containing only the model and
manifest gave the same held-out correct counts; Python socket operations
were denied throughout these CLI runs. No data or models published.
Model size all/latest 3,386/3,392 bytes. Model SHA-256 all
`aae6f5eed4000c2a7ef5fcfa1c4f9c7acf116bae69ec717fcdbf5b811166ced6`,
latest `ea0562ce4e716d19e7f8541ddaff3e3663b57061cb058d5f4fa0a2c2d43fb250`.
Report SHA-256 all
`da4a2f051802d5b2bc5a6d6d05ccf51d48d3f5110b2431a7a672e103b2b0dd35`,
latest `09d0fc31be406b3688379a2172c15471db2c29b3174f4bc5f56ae4f9c88d1ea3`.
20 chronological tests passed, including spy assertions that only the
selected recipe predicts the final batch, no overwrite, no silent
train on a changed CSV, strict trust/confirmation flags, and mismatch
refusal before deserialization. The development comparison is not
an independent test, safety validation, or SOTA evidence.

## A genuinely later batch arrives

Keep the trained bundle and original full CSV. If the person confirms
a new batch occurred after every original batch, score it without
changing the model, even if a prior result was poor:

```sh
agentic-automl check-table-time-model --bundle runs/first-chronological \
  --original measurements.csv --csv later-labelled.csv \
  --later-batch autumn --trust-local-model
```

Here the later CSV needs the same named measurements, recorded answer,
batch and (if present in the original) sample group. Every row must
be from the one explicitly named later batch, which must differ from
all named original batches. The owner, not alphabetical sorting or the
command, establishes chronology. The command replays the original
draft from the full bundle's report, checks the original CSV hash and
partition hash, and refuses exact measurement overlap or shared specimens
with **any** original row, including unused fitting or validation
records. Repeated measurements in the new batch, missing categories,
unknown categories or fewer than two records in a category also stop
before loading the fitted model. No score is issued, no examples
deleted or replaced. New exports bind the full draft fingerprint in
the manifest; earlier local exports can still be checked using the
original trusted report, original CSV, partition and model integrity
checks, but lack this additional draft fingerprint. The model and
manifest alone suffice for prediction, not this provenance-aware review.

The report returns anonymous category accuracy and the constant
reference on the same records. A clean overlap check is not proof of
independent specimens, measurement compatibility, actual chronology
or absence of other previously reviewed records. Do not use a scored
batch as a new final evaluation after choosing a different model.
No refit or automatic adoption.

### First fixed-model review on batch 9 (research-only)

Before scoring, keep both previously saved logistic classifiers,
with exactly the preceding 120/180/294 partitions. No selection,
tuning, added training labels, or model modification based on batch 9;
batch 10 not read for this run. Source CSV for batch 9 uses the same
32 recorded features and one named batch. All 470 records, category
supports 61/55/100/75/78/101, are scored on both.

| Frozen fitting history | Correct / 470 | Balanced accuracy | Category hits (manifest order) |
| --- | ---: | ---: | --- |
| All earlier batches | 146 / 470 | 25.23% | 0/0/100/17/0/29 |
| Latest fitting batch | 230 / 470 | 49.35% | 0/55/0/24/50/101 |

The latest-history recipe is better here in aggregate but **completely
misses two categories**; all-history misses three. Neither is a reliable
instrument. The category with 100 hits in all-history has zero hits in
latest-history. Overall scores can hide this difference. No assertion
that time causes the change, or that one training choice is universally
best. This was the first model scoring of batch 9 in this project,
but the source audit inspected its metadata/keys and it belongs to the
same experiment; not new-device evidence or a formal SOTA test.

Batch-9 local CSV SHA-256
`b044ae9da41f8364f44ceb4429f99784900ee0feaa1c76c3ec13ce493d529c39`.
Both old frozen bundles yielded identical reports twice, with every
file byte unchanged. Replayed new exports have byte-identical model,
split and training report; only the manifest additionally binds the
full draft. Their later-review JSONs are also identical to the old
bundles, SHA-256 all
`0981a493ff0679401d909dc335e30a2d9906a7397151b26f6b00304bf6e3953d`,
latest `054793c658580298b9b38c8beb59a189ef490ecec8d3c63f56315fa090811e79`.
Original audit JSON also remains byte-identical. Python sockets
denied in the actual CLI replay. No source rows, predictions, or
model weights published. 26 chronological tests, including overlap
with unused original records, specimen overlap, changed draft,
changed original and model hash refusal before deserialization.
