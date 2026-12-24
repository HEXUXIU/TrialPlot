# When the answer is a number, not a category

A material's strength, a heating load, or the time a task takes may
be a numerical result. The new separate **read-only preparation**
command checks a local numeric CSV without treating every distinct
answer as a classification category. It does not itself train, score, or
export a model. A separate explicit run is available after reviewing it.
The existing classification commands are unchanged.

```sh
python -m agentic_automl check-numeric-target --csv measurements.csv --target heating_load --feature-column wall_area --feature-column glazing_area --group-column design_id > numeric-draft.json
```

Explicitly name one answer column and every measurement the future
predictor should be allowed to see. Other columns are ignored, including
other numerical outcomes. If several rows belong to one building
design, specimen or device, supply its group ID to keep those rows
together. If you are predicting new designs, a row-level split can
give a misleading impression even with no duplicated measurement.
The [Energy Efficiency development study](../benchmarks/active-learning/ENERGY-REGRESSION-DEV.md)
illustrates that distinction.

The command returns row and group counts for a proposed training pool,
model-choice partition and reserved review partition, plus fingerprints
of the exact CSV snapshot, column roles and row memberships. A seeded
shuffle divides whole groups by count: two fifth-sized parts for
validation/review, and the remainder for training. With no group
specified each row is its own group. Unequal group sizes can yield
unequal row counts; a too-small planned partition is refused rather
than silently splitting groups. This is a simple explicit proposal,
not a proof that all possible group splits have been explored.
By default, at least 20 distinct rows, at least five groups when explicitly
grouping, and 8/4/4 rows respectively in the resulting partitions are
required. These are local bounds, not evidence of sample sufficiency.

Up to 20,000 rows, 64 named numeric inputs and a 25 MB CSV are allowed.
Blank or nonfinite named values cause a local error. Exactly repeated
numeric input vectors, including signed zero, require clarification
before a split is proposed; different answers may be legitimate
measurement noise, so the command neither erases records nor presumes
an incorrect answer. Group identifiers are trimmed and compared
case-sensitively. Output includes column names and counts but no raw
numerical answers, feature vectors or group IDs. No file is written
by the command. Fingerprints and counts do not prove units, measurement
independence, suitable model performance, or that any model was trained.



## When identical measurements have different answers

The ordinary numerical draft stops when the same named input vector
appears more than once, including equal numeric values written
differently. A repeated experiment is not automatically a mistake.
To discuss what happened without erasing anything or fitting a model,
inspect the repeated observations explicitly:

```sh
python -m agentic_automl check-numeric-repeats --csv measurements.csv --target strength --feature-column ingredient_a --feature-column curing_age
```

This command accepts even a small table and records the snapshot,
number of distinct vectors, repeated records and how many repeated
vectors have differing answers. It calculates mathematical lower
bounds on the average and largest absolute errors for a deterministic
single-number prediction from those selected inputs, **on this exact
observed table**. For example, if two identical inputs give answers
20 and 40, no one fixed answer can be within less than 10 of both.
For the average bound, one median per distinct input minimizes the
sum of absolute errors across its repeated observations. All records,
including singletons, count in the denominator.

If you have a proposed error range, supply
`--max-mean-absolute-error` and/or `--max-absolute-error` in the
answer's units. The check can show that a proposed limit is impossible
on the observed records, or that this specific lower bound does not
rule it out. The latter does not say the model can meet it. Bounds
are computed exactly for the finite parsed binary64 values and printed
as conservative floating-point values; the comparisons use the exact
bounds before display rounding. An extremely small positive bound
can display as zero while still ruling out zero error.

This is not a forecast of test accuracy or a recommendation to
sacrifice precision. Ask whether a missing measurement, a different
quantity to predict, or repeat variability explains the difference.
The command leaves the original file, all records and normal split
guard untouched. It outputs no individual feature, answer or group
values, but aggregate bounds can still reveal aspects of the local
data: review before sharing. The [Concrete Strength development
study](../benchmarks/active-learning/CONCRETE-REGRESSION-DEV.md)
has a real example with a 16.5 MPa lower bound on the largest
observed error; it is not a structural engineering decision.

To find the records in your own file, explicitly add `--locate`.
This includes one anonymous repeat group per distinct repeated
input vector, with data-record numbers and physical starting line
numbers (both 1-based, so a quoted multiline field does not make
the two equivalent). It marks groups with different answers and
groups attaining the largest nonzero observed worst-error bound.
It does not label a record as wrong or print individual input or
answer values. Group numbers are local to the fingerprinted CSV
and ordered by first occurrence, not sample IDs; a changed file
requires a fresh check. Location and disagreement details may be
sensitive even without values. The default summary does not expose
them, and nothing is removed or rewritten.

Example on the pinned UCI Concrete file: group 4 contains records
107, 110, 112 and 115 (lines 108, 111, 113 and 116); it attains
the largest observed bound. All 19 repeated vectors and their
57 record positions are accounted for. This is a way to find
observations for a discussion, not to decide which to delete.

## If you intend to preserve repeated experiments

After discussing the repeated observations, keep them explicitly using
`--keep-repeated-measurements` when drafting the numerical target:

```sh
python -m agentic_automl check-numeric-target --csv measurements.csv --target strength --feature-column ingredient_a --feature-column curing_age --group-column sample_id --keep-repeated-measurements > numeric-draft.json
```

Only choose a group column if it has the correct sample/configuration
meaning. A shared measurement vector or named group links its records
into one component, including indirect links: if A shares a vector
with B, and B shares a sample ID with C, all three stay in the same
partition. This does not say A, B and C are physically identical.
Without a named group, exactly matching measurement vectors are kept
together, but unknown specimen identity is still unknown.

The draft counts all records, distinct measurement vectors, original
named groups (if supplied), linked groups and their allocation. It
requires at least 20 records, five linked groups, and the same
8/4/4 minimum partition sizes; no row-level fallback. No answer is
averaged or discarded. Each acquired record counts toward the training
budget; each reserved record counts in errors, including repeats.
The reviewed draft carries the explicit choice through training.
This preserves repeat variation, but still fits a point predictor,
not a distribution or interval. [Interval research](../benchmarks/active-learning/CONCRETE-INTERVAL-DEV.md)
is separate from the product.

On the previously studied UCI Concrete data, an explicitly constructed
mixture proxy (the first seven ingredient measurements, not verified
batch identity) gives 427 linked groups, keeps all 1,030 recorded
answers and 992 distinct full vectors, and produces 621/206/203
pool/validation/review records at seed 17. A 48-record training run
selected ExtraTrees and measured review MAE 7.95 MPa, maximum absolute
error 35.17 MPa. Every pair of partitions was disjoint in both exact
vectors and mixture proxies. This is a development replay only, not
a new independent benchmark or a safe engineering predictor.

## After reviewing the draft: train, inspect, take the model home

If the proposed rows, grouping and inputs match the intended
experiment, choose an explicit number of training answers (at least
eight and no more than the proposed training pool) and a new folder:

```sh
python -m agentic_automl run-numeric --csv measurements.csv --draft numeric-draft.json --budget 24 --output my-heating-model
```

The run rechecks the entire saved draft against the exact local CSV
snapshot and refuses changes in data, column roles or split. It selects
training rows uniformly with the seed from the draft, fits a median-only
baseline, a standardized Ridge regressor and an ExtraTrees regressor
(32 trees). All share the same acquired training records; the lowest
validation mean absolute error wins (ties prefer the earlier simpler
recipe). No model selection or training uses reserved review answers.
After selection, the chosen predictor and fixed median reference are
scored once on the reserved review records. The report separates
training, additional validation and review answers. This is not a
measurement-acquisition service: all answers must already be recorded
and parsed to check the table. The program does not purchase labels.

### An optional way to pick a small representative batch

If the number of training answers is limited and you want examples
spread across the measurements, discuss how to choose them **before**
confirming the numerical draft. Add `--acquisition representative`
to the `check-numeric-target` command. It records the choice and
its limitations without clustering, fitting or opening other data.
Save this new draft and review it; the training command has no
separate override. Omitting the option (or explicitly using
`--acquisition uniform`) keeps the existing uniform rule.

When a representative draft is explicitly run, it uses only named
predictors from the training pool. Standardize those measurements,
cluster into the requested number of parts and choose the existing
record nearest each cluster's center. No candidate answer, validation
or review measurement influences that selection. The same chosen rows
feed all three recipes; validation still decides which recipe to use.
The review stays reserved and does not choose between acquisition
rules. This selects existing records, not new synthetic observations.
It is limited to 8–200 selected rows and is not available with
`--keep-repeated-measurements`. If distinct comparable measurements
or separate cluster representatives are insufficient, stop without
training, deleting a record, reducing the budget, or silently changing
to uniform. Review another draft if desired.

Clustering may miss rare but important cases. The [numerical
acquisition studies](../benchmarks/active-learning/REGRESSION-DESIGN-DEV.md)
and [new-condition acoustic study](../benchmarks/active-learning/AIRFOIL-DESIGN-DEV.md)
show that geometry alone does not guarantee useful answers, and that
even mathematically motivated alternatives can lose to a simple
baseline. This optional rule is not a universal improvement. The
full, already recorded answers in this local table are still required:
this is not an automated service that performs physical measurements
or asks someone to label an unknown numerical target.

Development CLI replay on the pinned public UCI acoustic table
(1,503 records, explicitly constructed 106 exact recorded condition
tuples, seed17, no raw audio): 900 training-pool/310 validation/293
review records (64/21/21 groups). At 12 training answers, both
uniform and representative proposals selected Ridge by validation.
Their held-out MAE was 3.746 and 3.397 dB, respectively, while maximum
absolute error went **up** from 10.518 to 12.068 dB. Both outcomes
matter. Neither policy is promoted automatically, the review was
already development data, and this single split is not a final
comparison or an operational predictor. The two repeats of each
model export matched file-for-file, and the default draft/export
also matched the preceding checkout exactly. A separately copied
representative model/manifest pair predicted all 293 review inputs
identically, with the error independently recounted. This confirms
local execution and export, not reliability on a new experiment.
The [exact replay receipt](results/numeric-representative-development-2026-12-24.json)
records the run fingerprints (SHA-256
`b18e2908babf18b8c93b59e822880a04f5e7b8432a9342d881594c7665cc9e8a`).
To reproduce the public example, use the pinned archive and reader in
the [acoustic study](../benchmarks/active-learning/AIRFOIL-DESIGN-DEV.md)
and create a local table:

```sh
PYTHONPATH=benchmarks/active-learning:. python - <<'PYCODE'
import csv
from pathlib import Path
from airfoil_design_dev import read_source
x,y,g=read_source(Path("/tmp/airfoil.zip"))
with open("/tmp/acoustic.csv","w",newline="") as f:
    w=csv.writer(f)
    w.writerow(["frequency","angle","chord","flow","thickness","sound_pressure","condition"])
    w.writerows([*x[i],y[i],int(g[i])] for i in range(len(y)))
PYCODE
for method in uniform representative; do
    python -m agentic_automl check-numeric-target --csv /tmp/acoustic.csv \
      --target sound_pressure --group-column condition --feature-column frequency \
      --feature-column angle --feature-column chord --feature-column flow \
      --feature-column thickness --acquisition "$method" > "$method-draft.json"
    python -m agentic_automl run-numeric --csv /tmp/acoustic.csv \
      --draft "$method-draft.json" --budget 12 --output "acoustic-$method"
done
```

Use two separate, absent output folders. The example explicitly uses
development data, not a new independently recorded evaluation.
Final regression checks: 46 numeric-workflow tests, 30 answer-planning
tests and 120 active-learning tests passed. The same cluster routine
is shared with the existing local first-answer planner; its 24-record
plan on the unanswered copy of this public table was byte-identical to
the preceding checkout. A prefix of standardized measurements may
certify enough distinct rows for clustering; insufficient-prefix cases
still scan the full pool before refusing (100 randomized equivalence
checks). The draft was separately executed with ML imports and sockets
blocked. No default or automatic choice changed.

### Read the result

The reported mean absolute error and root mean squared error are in
the supplied answer scale. The reserved review also shows mean signed
error (prediction minus recorded answer), largest absolute error and the
counts above, below and exactly equal to recorded answers, for both the
selected predictor and the median reference. Equal numbers may cancel in
the signed mean even when individual errors are large. Exact equality is
not a domain-specific tolerance. These aggregates help reveal directional
bias without exposing individual answers and do not change model choice.
A poor score or a failure to beat the median
is not fixed by silently retrying.

If you already know what error your idea can tolerate, add optional
limits to **the draft command**, before fitting:

- `--max-mean-absolute-error 5`: the average absolute distance from
  recorded answers must be at most five of your supplied units.
- `--max-absolute-error 10`: every reserved review example must be
  within ten of its recorded answer, in the same units.

These numbers are illustrations, not default recommendations. Use one,
both, or neither; zero is allowed. If the application is safe only
within a particular error, discuss that with the project owner first.
The chosen limits are recorded in the saved draft and compared with
the selected model's reserved review after selection. Exact equality
with the maximum meets the limit. The run does not use them to pick a
model, alter a prediction, discard a bad result or automatically retry.
A missed limit still exports the model for inspection and explicitly
reports which condition failed. If no limit was agreed, there is no
automatic acceptance judgement. A limit met on this review does not
guarantee it will hold elsewhere. The draft is a local editable record,
not a cryptographically signed authorization.

A better score is not proof of
usefulness outside this test. The fixed recipe menu is deliberately
small; there is no active regression sampling, tuning or leaderboard
claim. The model directory contains a numerical-only manifest,
trusted-local Joblib model, JSON report and zero-based split record
indices. These are separate from classification bundles.

Create a new CSV with only the exact ordered measurement columns
(no answer or group column). Prediction runs locally:

```sh
python -m agentic_automl predict-numeric --bundle my-heating-model --csv new-measurements.csv --trust-local-model
```

Only load models you generated and trust: Joblib can execute code.
The command verifies the saved model-file fingerprint and recorded
dependency versions before loading; that does not prove safety,
cross-platform compatibility or that the model is suitable for new
measurements. Output is an ordered array of numerical predictions,
not categories or probabilities. No retraining or new file is
created by prediction. The numerical commands do not use the
classification-specific check-bundle or model comparison interface.


## Check a saved predictor on genuinely new recorded answers

When you have measured further examples, keep the original full CSV
and original trusted export (including its report). The new table
must contain the saved named input columns, numerical answer column
and sample-group column if the original trial used groups. Column
order is immaterial here; other columns are ignored. Use the same
units and the same meaning for the group IDs in both tables.

```sh
python -m agentic_automl check-numeric-model --bundle my-heating-model --pool measurements.csv --csv new-recorded-answers.csv --trust-local-model
```

The command checks the original CSV fingerprint against the saved
draft in the report, checks model bytes and dependency versions
before loading, and by default refuses repeated vectors within either
table. It always refuses any exact matching measurements or configured
sample-group overlap with **the entire
original table**, including records not used for training and the
original reserved review. It never silently removes an example.
An original draft explicitly permitting repeats is honored when the
original CSV matches its snapshot. If the new review itself contains
legitimate repeats, separately confirm them with
`--keep-repeated-measurements` on the review command. All its answers
then count separately; cross-table matching still refuses scoring,
even with the option. The choice is not inherited from the draft.
If the original trial did not specify a group column there is no
group check; different numeric values alone do not establish new
specimens, independence, units or correct answers.

For a separate read-only check of the two tables first, use
`check-review-separation` with the same named
measurement and optional group columns. You can pass that command's
`review_sha256` value as `--expected-csv-sha256` to the numerical
model check. It refuses changed bytes. The reviewed records are
parsed once for the overlap and prediction computations rather
than reopening the review CSV.

The result reports aggregate errors and the original draft's
optional limits with observed values; there is no retraining,
adjustment, new file, or automatic retry. It does not include raw
examples or group IDs. A copied model and manifest alone can make
predictions, but cannot perform this origin-checked review without
the original report and CSV. The trusted local report is a record
of the trial, not a signed guarantee of training provenance.
Do not load someone else's untrusted Joblib file.

## Check your installation without project data

From a checkout, run the numerical-only installed-package smoke test
using your installed TrialPlot environment:

```sh
/path/to/your/venv/bin/python scripts/smoke_installed.py --numeric-only
```

The test builds a fictional 40-row table in a temporary directory,
checks that a changed draft is refused before training, uses 16
training answers, and verifies that the three acquired/validation/review
sets do not share group IDs. It takes the model and manifest alone to
a separate folder and recalculates the review error from prediction
output; then it checks that an altered model is refused. It does not
need or modify your real data. Python socket operations in the CLI
subprocesses are denied as a regression guard, not an OS sandbox.
The smoke also uses a separate 82-record fictional table with
two repeat vectors and ten original groups linked into eight.
It checks the mathematical repeat audit, default refusal,
explicit repeat draft, preservation of every record across the
three partitions, separate review consent, and refusal of vector
and sample-group overlap even after consent. Review errors are
recounted from offline predictions; the original file and exported
bundle remain unchanged. The default full smoke test also runs
these numerical checks.

If your objective is to predict later observations from a chronological
series, see the separate [forecast data audit](forecast-preparation.md).
It checks explicit time boundaries and past-label availability without
fitting, rather than treating every row as an exchangeable example.

## Two saved predictors, the same separately recorded examples

You may want to understand the cost of switching from one numerical
model to another. The comparison is not a contest or a decision to
replace a model. Both saved predictors must describe the same ordered
inputs, answer column and sample-group role, and both must be trusted
local exports using the same recorded dependency versions. Matching
column names alone do not prove matching units.

```sh
python -m agentic_automl compare-numeric-models \
 --first first-model --second second-model \
 --first-pool first-original.csv --second-pool second-original.csv \
 --csv separately-recorded.csv --trust-local-models
```

Supply each model's entire original CSV, including the original
reserved review, not just the rows it learned from. If both used the
same exact path, the program parses that original snapshot once and
checks both saved fingerprints against it. The new table is parsed
once for both models. Before either model is deserialized, the same
review records are checked for exact predictor-vector overlap and
configured sample-group overlap with **both** original tables.
Any overlap, incompatible roles, bad fingerprint, or incompatible
recorded versions refuses the comparison; no rows are silently
removed. A dependency mismatch with the installed environment also
fails before loading. An explicit `--expected-csv-sha256` binds the
comparison to the previously reviewed bytes. This is a local trust
contract, not proof of independently gathered samples, units,
training provenance, or safe model files.

Read the two review summaries separately, including the average
absolute error, direction of signed bias, and largest absolute error.
The paired counts show how many *same* recorded examples each
predictor came closer to, or where the absolute errors were exactly
equal as computed. These counts and the two error differences are
not votes, equivalence within a practical tolerance, or a confidence
interval. A smaller average with a larger worst error can be a
real tradeoff. The two predictors may use different learned recipes
and training amounts; this comparison cannot attribute a difference
to one setting alone. Any original error limits are shown separately,
not silently turned into a common selection rule. An explicit
`--keep-repeated-measurements` counts every recorded answer in a new
review with within-review repeated measurements, but never permits
overlap with the original pools. Repeated rows are not independent
evidence. No model is preferred, changed, retrained or uploaded;
a new training trial requires a separately agreed plan and fresh
evaluation records.

If you want to inspect individual disagreements rather than just
summaries, add `--locate-differences` to the same command. This reports
total counts and the first 20 record numbers in file order for each
of the three closer/equal-error categories, plus records at each
model's largest observed absolute error (all exact ties count).
The numbering starts at 1 after the header; a quoted multiline
record still counts as one. These positions refer only to the exact
review CSV fingerprint in the report, not physical line numbers
or original sample IDs. Explicitly kept repeat readings each retain
their own position. The output does not include inputs, answers,
predictions or groups. Positions themselves may be sensitive in
your context, so review them before sharing. These are investigation
pointers, not exceptional cases to delete or labels to change.
Without the option the original summary is unchanged.

### Real local development replay (no final benchmark claim)

In the public acoustic measurement example above, keep the exact
recorded condition tuples whose derived integer identifier is
divisible by five in a separate file **before** preparing either
trial. This yields 1,179 original rows (84 condition groups) and 324
separate review rows (22 groups). Both original trial drafts used
727/216/236 training-pool/validation/review records and 12 acquired
training answers. First used uniform acquisition and selected
ExtraTrees; second used representative acquisition and selected
Ridge, each by its own validation score. The later comparison
therefore measures the saved models, not a controlled estimate of
the acquisition rule's causal effect.

| Same separate 324 measurements | First | Second |
|---|---:|---:|
| Closer to recorded answer | 138 | 186 |
| Mean absolute error (dB) | 4.984 | 4.115 |
| Largest absolute error (dB) | 19.283 | 19.549 |
| Mean signed error (dB) | -1.494 | +1.279 |

No equal-error ties. These reviews are new relative to the two
particular saved models, not untouched project data: the source was
used previously in development. Do not tune or choose models using
these same scores and then report them as a fresh test. The second
has a lower mean but a slightly larger maximum and a different
direction of bias. No recommendation to switch follows.

Reproduce from the previously derived `/tmp/acoustic.csv`:

```sh
python - <<'PYCODE'
import csv
with open("/tmp/acoustic.csv", newline="") as f:
    reader=csv.reader(f)
    header=next(reader)
    rows=list(reader)
with open("/tmp/acoustic-original.csv","w",newline="") as a, open("/tmp/acoustic-later.csv","w",newline="") as b:
    wa,wb=csv.writer(a),csv.writer(b)
    wa.writerow(header)
    wb.writerow(header)
    for row in rows:
        (wb if int(row[-1])%5==0 else wa).writerow(row)
PYCODE
```

Rerun both draft/export commands in the preceding example with
`/tmp/acoustic-original.csv` and distinct absent output folders,
then compare both saved models with this same original CSV and
`/tmp/acoustic-later.csv`. Three comparison runs produced the same
JSON bytes; each single-model review also matched the original
pre-comparison implementation exactly. Pair counts were independently
recounted using the individual exported predictors. The
[comparison receipt](results/numeric-pair-development-2026-12-24.json)
records the exact inputs and model fingerprints. 46 existing numeric
workflow tests and six paired-comparison tests passed, including
overlap with only the second pool, a stale review fingerprint, a
corrupt second model and mismatched schema before either load,
reversal, exact ties, and repeated-review refusal. No interactive
UI, human study, or SOTA claim.

On the same 324-record public development review, the optional
location report identifies the largest observed absolute error of
the first model at record 278 and of the second at record 256.
Independent predictions from the saved local exports reproduced all
three paired categories and both largest-error indices; two located
reports matched byte-for-byte, and the ordinary summary matched the
previous version byte-for-byte. See the [location receipt](results/numeric-pair-locations-development-2026-12-25.json).
These are pointers for discussion, not evidence of a cause or
instructions to exclude observations.

## Before you've recorded the answers: reserve a measurement budget

If your measurements or candidate experiment settings exist, but
collecting the numerical answer needs time or money, discuss how
many new results you can actually obtain. To make the entire
measurement bill visible, separately budget fitting answers,
answers used to choose the model, and answers kept aside to check
the chosen model. All three cost real work. A small validation
or review set will not establish strong generalization.

Use a local candidate CSV with the named target column **blank on
every record**, named finite numeric input measurements, and (when
new specimens/configurations matter) an explicitly named group.
This currently supports distinct input vectors only, not repeat
measurements or continuation. It reserves whole groups exactly
as the complete numerical draft would before selecting any
specific suggested records.

```sh
python -m agentic_automl plan-numeric-measurements \
 --csv candidate-measurements.csv --target strength \
 --feature-column ingredient_a --feature-column curing_age \
 --group-column mixture_id --fit-answers 12 --validation-answers 8 \
 --review-answers 8 --acquisition representative > measurement-plan.json
```

The example proposes **28 total new answers**, not just 12.
The read-only plan checks at least 8/4/4 answers, at most 200
total, and available records in each reserved partition; any
infeasible budget or repeated input refuses before a suggestion.
The user explicitly chooses uniform or representative fitting
acquisition. Validation and review suggestions are separately
seeded uniform samples from their own disjoint reserved pools;
changing fitting acquisition does not change either. The
output includes the exact candidate CSV fingerprint and reserved
split fingerprint, counts and record locations (data record
number after header and physical starting line), not input
values, raw group names or answers. It never inserts placeholder
answers, edits the CSV or starts model training. Choosing
representatives may miss rare conditions; even an exact group
split doesn't prove experimental independence. Check units and
what a group means first.

**Current boundary:** use the check below to verify recorded
answers against this plan and the separate confirmed training command
when every requested answer is present. Version 1 plans retain their
original historical note so prior saved plans replay unchanged. The
existing complete-table numerical workflow still requires every target
answer. Do not fill dummy
values or discard unselected candidate rows and resplit the
subset to make training appear to work; that would silently
change the reserved evaluation. Discuss any changed plan before
collecting more answers and keep review results away from recipe
selection.

### Real input-only development replay

Used the previously inspected public [Yacht table](../benchmarks/active-learning/YACHT-BLEND-DEV.md)
only as a local candidate-feature example, with all 308 target
cells blank, and exact geometry tuple giving 22 groups. The
candidate draft reserved 196/56/56 records and proposed 12/8/8
answers, total 28. Uniform fit suggestions cover eight groups,
representative fit suggestions cover twelve; both use the same
four validation and four review groups and the exact same
validation/review record positions. Only input features enter
representative acquisition. This counts group coverage, not
quality or a causal claim. Both proposals reproduced byte-for-byte.
A separate, all-answers-present copy yielded the exact same
reserved split; the ordinary complete-table draft was byte-for-byte
unchanged from the prior release branch. See the
[receipt](results/numeric-measurement-plan-development-2026-12-25.json).
No new labels collected, no model fitted.


### When some or all of the requested answers arrive

Keep the original candidate CSV unchanged. Work on a separate
copy with the same header, record order, input measurements,
group and other fields. Only fill requested target cells, using
finite numerical answers in the agreed units. Empty cells remain
empty; do not use zeros as placeholders.

```sh
python -m agentic_automl check-numeric-measurement-answers \
 --candidate candidate-measurements.csv --answered recorded-copy.csv \
 --plan measurement-plan.json
```

The checker first replays the exact original plan and its full
candidate snapshot, then verifies the copy's unchanged non-answer
fields and record positions. It refuses altered plans, added or
removed rows, reordered fields, answers outside the request,
nonfinite answers, or an altered original file. It reports
recorded and missing counts per agreed role, plus missing record
numbers, without values, predictions or raw group identifiers.
Compare the original, plan, and checked copy fingerprints before
subsequent use. A missing answer is not a failure; the draft can
remain on the desk. A fully recorded plan is also not permission
to train or proof of correctness. No model is fitted or file
modified. An explicit verified training step on these reserved
records is still required; it is never triggered by the check.

In the same public development example, copy the already recorded
answers for exactly 28 planned rows (not real new measurements).
A second copy leaves one requested answer per role blank: 11/7/7
of 12/8/8 recorded. Both read-only checks reproduced twice,
and the original plan remained byte-identical; see the
[receipt](results/numeric-measurement-answer-check-development-2026-12-25.json).
No performance score or automated continuation.


### Train only after reviewing the recorded answers

When all requested records are present and the user has reviewed the
check, use its two fingerprints (replace these placeholders with the
actual lowercase SHA-256 values). The original candidate, plan and
answered copy are checked again before fitting. A changed file,
incomplete answer set or existing destination refuses rather than
silently changing the trial.

```sh
python -m agentic_automl run-numeric-measurements \
 --candidate candidate-measurements.csv --answered recorded-copy.csv \
 --plan measurement-plan.json \
 --confirmed-plan-sha256 PLAN_SHA256 \
 --confirmed-answered-sha256 ANSWERED_SHA256 \
 --output runs/measurement-model
```

The fixed three-recipe menu sees only the recorded fitting and
validation roles. The chosen model and median reference are then
scored on the reserved recorded review role. All other target cells
stay blank. There is no resplit, new measurement, retry, or upload.
The saved report includes the pre-training check and original plan,
and `split.npz` records the zero-based original candidate positions
of the three answered roles. The model and numerical manifest work
with the existing `predict-numeric` command (use a trusted local
bundle and the exact recorded feature order).
The later-review and pairwise comparison commands also support these
measurement-plan exports. Use the original **fully unanswered candidate
CSV**, not the recorded copy or the subset actually used for fitting,
as the pool. See below. Fingerprints identify
the reviewed bytes, not the authenticity of consent or measurements.
A small review set is not a reliable generalization estimate.

The public 308-row development replay above used only its requested
12 fitting, 8 validation and 8 review answers. Ridge was selected
(validation MAE 4.834, ExtraTrees 4.860, median 8.699); reserved
eight-record review MAE 4.583 versus median 8.091, with maximum
absolute error 21.747 and seven underestimates. Both exports matched
byte-for-byte; independent direct recipe selection on the original
record positions and portable reload reproduced the scores and
predictions. These are recorded historical answers, not a new
measurement campaign, independently confirmed quality or SOTA.
See the [receipt](results/numeric-measurement-run-development-2026-12-25.json).


### Review a measurement-plan model against separate recorded answers

Use the same existing review commands with the original fully unanswered
candidate table. The model bundle's recorded plan and answer-check
receipt must be consistent, with matching schema, original candidate
fingerprint and record count. An answered copy is not an acceptable
substitute for that original. Every original candidate vector and
configured sample group, including unrequested rows, must be separate
from the new review. The report is a local trusted record; these checks
are not cryptographic proof of training provenance or of independence.

```sh
python -m agentic_automl check-numeric-model \
 --bundle runs/measurement-model --pool candidate-measurements.csv \
 --csv separately-recorded.csv --trust-local-model
```

The same rule applies to each `--first-pool` and `--second-pool` in
`compare-numeric-models`. Ordinary complete-table numerical exports
still use their original full table. A pair may combine these two
export types if their ordered measurement columns, answer, group
role and software versions match. Neither model loads before the
two original source checks and shared review overlap check succeed.
The commands do not fit, change or recommend either model.

On the previously inspected public acoustic development partition,
we emptied all 1,179 original answers and replayed 12/8/8 planned
answers for each acquisition. The chosen uniform ExtraTrees and
representative Ridge exported the **same model bytes** as the earlier
complete-table development workflow that used the same fitting rows
and winning recipes. On the same separate 324 records, MAE was
4.984 versus 4.115 with 138 versus 186 closer predictions; neither
tied. The representative run's largest error was slightly worse
(19.549 versus 19.283). Two comparisons matched, independent prediction
recount confirmed all paired counts and neither bundle changed.
This validates the new workflow, not a new efficacy result, causal
comparison or independent SOTA evaluation. [Receipt](results/numeric-measurement-review-development-2026-12-25.json).

### Decide what an acceptable error would mean before training

If the owner has agreed what differences would matter for the intended
use, optionally include **one or both** of these flags when proposing
numerical measurements:

```sh
python -m agentic_automl plan-numeric-measurements \
 --csv candidate-measurements.csv --target strength \
 --feature-column ingredient_a --feature-column curing_age \
 --group-column mixture_id --fit-answers 12 --validation-answers 8 \
 --review-answers 8 --acquisition representative \
 --max-mean-absolute-error 4 --max-absolute-error 10 > measurement-plan.json
```

The numbers are examples, not recommended tolerances. The first is
the maximum acceptable average difference; the second is the maximum
acceptable individual difference, both in the answer's original units.
Both must be finite and nonnegative. Leave either or both unspecified
if that decision has not been made. The plan and the read-only
answer check record the optional limits; the existing confirmed-plan
fingerprint binds those exact values. A changed plan invalidates
the old fingerprint, even if the measurement rows have not changed.

These limits **do not influence acquisition, fitting or recipe
selection**. They are checked only after the reserved review. If the
model misses a limit, the model and measured result still belong
on the desk; no automatic retry, new answer request, target revision
or promotion is started. The same recorded limits are checked on later
separate review records. In a comparison, each model may have different
limits, so their pass/fail flags are not a common ranking. The
average and largest observed differences are not uncertainty intervals
or guarantees for future samples.

As a mechanics check using the already-inspected development acoustic
example, illustrative limits of 4/10 dB pass the eight-record reserved
review (3.575/6.110) but miss both on the other 324 records (4.115/19.549).
The stricter illustrative limits 2/5 dB miss both on both reviews.
Model, manifest, split and predictions are identical with either choice
and with no limits; all 324 paired absolute errors tie. The historical
plan and answer-check output remain unchanged without optional flags.
These limits are retrospectively chosen purely to demonstrate the
mechanics, not a prospective research success or a SOTA result.
[Receipt](results/numeric-measurement-limits-development-2026-12-25.json).

### A small worksheet instead of editing the full candidate table

After the person reviews the exact measurement plan, save a small local
worksheet containing only its requested records. Compute the SHA-256 of
that saved plan (for example, `sha256sum measurement-plan.json`) and
supply its reviewed lowercase fingerprint:

```sh
python -m agentic_automl export-numeric-measurement-sheet \
 --candidate candidate-measurements.csv --plan measurement-plan.json \
 --confirmed-plan-sha256 PLAN_SHA256 --output runs/measurement-sheet
```

This command replays the plan against the unchanged candidate bytes and
refuses a changed plan or existing destination. In the new private
local folder, `measurements.csv` contains the original one-based
data-record number, the named numeric measurements (prefixed
`measurement: ` in the headings), and one blank recorded-answer
column. It contains no group identifiers, extra columns, unrequested
records, or fitting/selection/review assignments. Keeping these roles
in the plan, not the measurement sheet, avoids treating a record
differently just because it will later check the model. The original
record number allows finding other context on the original table if
needed. Values and column names can still be sensitive. Do not upload
or share the worksheet unless authorized. A separate manifest records
the candidate, plan and blank worksheet hashes and requested count,
not the measurement values. Use the exact original units.

Fill only the recorded-answer column; keep the worksheet's headings,
record numbers and measurements unchanged. Spreadsheet software may
reformat long numbers, identifiers, or line breaks, so preserve the
original CSV and check your edited copy. Blank means not yet measured.
**The worksheet is not itself a training table.** When some or all
answers are ready, explicitly import them into a new private folder:

```sh
python -m agentic_automl import-numeric-measurement-sheet \
 --candidate candidate-measurements.csv --plan measurement-plan.json \
 --sheet filled-measurements.csv --confirmed-plan-sha256 PLAN_SHA256 \
 --output runs/measurement-answers
```

The import replays the same plan and requires exactly the original worksheet
headings, record numbers, order and measurement strings. It rejects missing
or extra records, changed measurements and nonfinite or formula answers
before creating an output folder. Partial completion is fine. Blank answers
remain blank; no values are inferred. In the new folder, `answered.csv`
restores the complete original table with only the supplied answers added,
and `import-manifest.json` records the original and filled worksheet hashes
and the ordinary answer-check receipt, including missing record numbers.
CSV quoting, BOM and line endings may be normalized; decoded non-answer
fields are preserved. The full answer copy is **private** and includes the
original columns excluded from the worksheet. Use a fresh destination each
time; no original file is overwritten.

Review the nested `checked_answers` receipt before the separate explicit
`run-numeric-measurements` step. Its plan and answered CSV fingerprints
are the required confirmations; partial copies cannot start fitting.
Neither export nor import creates measurements, fits a model, or starts
another task.

In the public acoustic development replay, we reconstructed the original
1,179 candidate rows, plan and prior answered-copy fingerprints from
the pinned public archive. The worksheet contains the exact 28 requested
rows in original record order, all answer cells blank, 1,262 bytes
versus the original 45,530-byte input-only candidate table. Two exports
matched byte-for-byte; original files and earlier answer-check
behavior were unchanged. This verifies mechanics only, no new
measurement or accuracy claim. See
[receipt](results/numeric-measurement-sheet-development-2026-12-25.json).

The subsequent worksheet-import replay reused that same historical
public acoustic example. A fully filled worksheet reconstructed the
previous 1,179-row answered CSV byte-for-byte (28/28 answers). A partial
worksheet retained 25/28 answers, one missing in each of the three
roles. Each import was repeated with identical files, independently
checked by the existing answer checker, and left all inputs unchanged.
No new measurements or model fitting occurred.
[Import receipt](results/numeric-measurement-sheet-import-development-2026-12-25.json).

### Before trying the model on new measurements

If a new specimen is thicker, larger, hotter or otherwise outside the
original measurements, you may want to discuss that before relying on
a prediction. For exported numerical models, run this local read-only
descriptive check:

```sh
agentic-automl check-numeric-input-range --bundle runs/numeric-model \
 --pool original.csv --csv new-inputs.csv --locate
```

Use the full original CSV associated with the model's report; for a
measurement-plan export this is the **full unanswered candidate table**,
not the filled answer copy. Supply the same ordered feature columns as
`predict-numeric`. The check verifies the original table and model file
fingerprints, validates finite new input values, and counts records below
or above the minimum and maximum of each original feature, as well as
records outside at least one range. Equality sits within range. Optional
`--locate` gives the first 20 one-based data-record numbers outside any
range. The report pins the exact input bytes and identifies column names,
but does not print measurement values, bounds, answers, or sample IDs.
Keep column names private if needed. No model is deserialized and no
prediction, fitting, or new task starts. This command is not an
authorization to load an untrusted model, and does not certify dependency
compatibility.

A result of zero outside does **not** mean the model has encountered the
combinations. The reference is the whole original table, including rows
never presented to the model for fitting. A check of independent
coordinate ranges cannot detect all changes in data distribution,
unmeasured confounders, or extrapolation within the bounding box. This is
a warning to discuss a change, not a learned uncertainty estimate or a
reason to automatically decline the user's intended task. It does not
change the existing prediction command.

In the fictional paper-drying exercise, 9 of 12 new records exceed the
original thickness range (none exceed the temperature range); the other
3 still need their actual answers checked. In the previously inspected
public acoustic development case, all 324 distinct later-condition
records lie within every individual original range despite the existing
error profile. Both counts matched independent recounts, repeated exactly,
and left the original model files and predictions unchanged. This is a
mechanics test, not a model-quality or SOTA result.
[Receipt](results/numeric-input-range-development-2026-12-25.json).

### Finish the measurements over several sessions

You do not have to fill all the cells in a single sitting. If you have
two or more partial versions of the same compatible worksheet, supply
them together instead of copying answers by hand:

```sh
agentic-automl import-numeric-measurement-sheet \
 --candidate candidate-measurements.csv --plan measurement-plan.json \
 --sheet monday.csv --sheet thursday.csv \
 --confirmed-plan-sha256 PLAN_SHA256 --output runs/combined-answers
```

Supply up to eight local worksheet copies. Each must have exactly the
expected rows, headings, record order and original measurement strings
from the confirmed plan. Keep these worksheets private and do not assume
that the file name establishes who measured an answer. The check can
verify compatibility, not the actual provenance or correctness of a
measurement.

The union of nonblank recorded answers becomes the new answered copy.
A blank never erases a previously recorded answer. The same exact
decoded nonblank answer string appearing on different worksheets is
counted once. Byte-identical repeated worksheets are deduplicated by
their fingerprint and are not independent evidence. If two nonblank
answer strings differ, even `1` versus `1.0`, the command stops and
identifies the original data-record number without printing either
answer. Discuss what happened, retain the original copies, and
deliberately resolve the disputed cell in a separate edited copy
before combining compatible worksheets. No automatic average, rounding,
newer-file-wins rule, or output folder on conflicts.

The new private folder contains `answered.csv`, `import-manifest.json`,
and a small `merged-measurements.csv`. The latter contains only the
original requested inputs and combined answers, and can itself be
included alongside a later partial worksheet (using the same confirmed
plan and original table). The manifest lists sorted unique input
fingerprints, each filled count, supplied sheet count, and the number
of original records with identical nonblank overlap across distinct
sheet byte snapshots. It also preserves the ordinary answer-check
receipt and fingerprint of the merged worksheet. It does not print
measurements, answers, private path names, or group IDs. A single
`--sheet` retains its original receipt and behavior. All versions
remain local; incomplete answers still cannot start training.

In a replay using the previously inspected public acoustic data, split
the 28 earlier answers into 3 worksheets (11, 11, 10 values, 4 exact
overlaps). First two combined to 20 answers. Adding the third brought
that to 28. Reversing the source order produced identical manifests
and files, and resuming from the merged partial sheet gave the same
full-size answered CSV byte-for-byte as the earlier single import.
A deliberately conflicting answer was refused; the original input
files and single-sheet receipt were unchanged. These are historical
answers and a mechanics check, not newly collected observations or a
training/SOTA result.
[Receipt](results/numeric-measurement-sheet-merge-development-2026-12-25.json).

### A table already has some answers, but there was no saved plan

Do not start over or pretend all the existing answers are missing.
Before planning more measurements, inspect the record coverage:

```sh
agentic-automl check-numeric-answer-coverage --csv partial.csv \
 --target measured_value --feature-column input_a \
 --feature-column input_b --group-column batch_id --locate
```

Name only the actual numerical answer, measurement inputs available at
prediction time, and optional sample group. The report counts recorded
finite answers versus empty or whitespace-only answer cells (zero is
a recorded value); nonblank nonnumeric or nonfinite tokens are rejected.
It keeps all records and separately counts exact parsed numerical input
vectors with all, none or some answers. Repeated inputs with different
recorded values are counted without deciding whether the variation is
legitimate. It never fills a missing answer from another record with
the same input.

With an explicit group column, it counts groups with all, none or some
answers, and the number of connected components if groups containing
identical input vectors are linked. This is not an actual split or an
independence certificate; it highlights potentially linked data for
discussion. Optional `--locate` gives up to twenty original record and
physical starting-line locations each for blank answers and recorded
answers on vectors with distinct observed values. It does not print
values, group IDs or paths. Column names and locations can still be
private. Counts refer to the pinned file bytes. No file is written and
no model is fitted.

**Blank count is not a required measurement budget or a task list.**
For the old public acoustic example, the full candidate has 1,179 rows,
84 condition groups. The partial answer copy (25 recorded / 1,154 blank)
has 23 mixed groups; the *completed* 28-answer measurement plan still
has 1,151 blank cells and 26 mixed groups. In that case only the original
plan's answer check tells us what is pending: 28 of 28, nothing missing.
For a table without an earlier plan, the coverage report helps discuss
what has already been measured and what new independent review should
look like, but does not create a training-ready split. Do not convert a
mix of known and unknown outcomes into an all-blank table or erase
measurements. The ordinary full-answer trainer and all-blank planner
still reject mixed inputs.

The historical replay independently recounted record and group
denominators and checked the 25/28 recorded counts against the existing
plan checker. All three snapshots and outputs repeated exactly. This
is a data inventory, not a claim of accuracy, independence or SOTA.
[Receipt](results/numeric-answer-coverage-development-2026-12-25.json).

### Propose extra measurements without throwing away previous answers

If the mixed table has no earlier plan, one explicitly conservative
option is to treat **all previous recorded answers as potential fitting
data**, not as independent validation or review. This is a proposed
design only, appropriate if the person confirms that these records
may be used for fitting. It must not be used to turn already inspected
test results into a new "independent" evaluation.

```sh
agentic-automl plan-numeric-supplement --csv partial.csv \
 --target measured_value --feature-column input_a \
 --feature-column input_b --group-column batch_id \
 --use-existing-for-fit --fit-new-answers 12 \
 --validation-new-answers 8 --review-new-answers 8
```

The command requires a mixture of finite recorded and blank answers.
Every group with any recorded answer stays on the fitting side.
Only wholly blank groups are considered for the new validation
and review reservations, and they must be different groups.
If no group is supplied, one record is treated as one group;
the tool cannot infer independence. Identical measurement vectors
are refused for clarification, not removed or collapsed.

Given the two requested new evaluation budgets (v,r), allocate
each available wholly blank group to validation, review, or neither.
The algorithm minimises the total number of rows reserved away
from potential fitting while covering both budgets; it never splits a
group. Its dynamic program tracks capped capacities
$\min(v, a), \min(r, b)$ and minimum cost (sum of actual reserved
group sizes). A state with the same capacities but a lower cost dominates
a higher-cost state because future allocations are identical. Once
$v+r$ total reserved rows are achieved, no lower cost is possible.
For a size $s$, at most $\lceil v/s\rceil+\lceil r/s\rceil$ groups of
that size need consideration: more would contain a redundant group in
one role whose removal preserves capacity and lowers cost. This
bounds the search even if thousands of same-size groups exist.
A fixed seeded order resolves ties. **This minimises reserved
rows, not expected error or number of new measurements to pay for.**

The proposal samples the requested new fitting, validation and review
locations uniformly within their eligible pools, with exact data-record
numbers and physical starting lines. All other reserved evaluation
rows are still excluded from fitting in this proposed design.
If even the minimum reservation would leave too few blank fitting
rows or cannot satisfy distinct evaluation groups, the command stops.
It never relaxes the split or lowers a budget automatically.
Choose at most 200 total additional answers, at least 4 new validation
and 4 new review, and at least 8 existing plus new fitting answers.
Historical answer magnitudes do not influence any partition or choice.

A blank answer itself does not prove that a record has never been
seen or that groups are independent. Discuss measurement units, old
selection history and the actual prospective review separately. The
plan fingerprints the input, reserved partitions and previously recorded
positions. It neither collects data nor starts fitting. A separate
supplemental worksheet and explicitly confirmed fitting step are available below.
The ordinary all-blank worksheet and runner intentionally
refuse this different plan state.

Historical public acoustic development replay: from the previously
filled 25/1,179 records (23 groups with some known answers), the
proposal keeps all 25 for potential fitting, requests 12 more fitting
answers and 8 each for new validation/review, and chooses disjoint
wholly blank groups of 8 and 9 rows. The 17-row reservation is
minimal: only one eligible group has 8 rows and no eligible group
is smaller, hence two groups need at least 8+9. All 28 requested
positions are blank; old answer groups and all three requested
roles are disjoint. No new measurements were actually collected and
no model was fitted. This is a deterministic design replay, not a
new independent scientific test or a SOTA result.
[Receipt](results/numeric-supplement-plan-development-2026-12-25.json).


### Check supplemental answers without replacing old measurements

Keep the mixed CSV and the exact supplemental JSON together. After
the plan is reviewed, enter the requested new numbers into a separate
copy, preserving **every original recorded answer** and all unrequested
cells (even a different spelling of the same recorded number is a change).
The normal blank-table worksheet remains incompatible with this plan.
Use the dedicated supplemental worksheet if you prefer a small file.

```sh
agentic-automl check-numeric-supplement-answers \
 --original partial.csv --plan supplement.json --answered partial-new.csv
```

The checker replays the original design before reading the answered copy.
It rejects changed fields, headings or order, overwritten old answers,
new answers outside the plan, and non-finite numbers. It reports old
fitting answers separately from newly recorded fitting, selection and
review answers. Missing planned answers are listed by record number;
other blank cells are not outstanding tasks. No answers themselves are
shown, no files are written and no training begins. A checked plan and
answer copy still require separate explicit approval before fitting.

A historical acoustic replay preserved all 25 prior records in both
copies. With one omitted new measurement per role the checker reported
25/28 new answers (11 fitting, 7 selection, 7 review). The complete copy
reported 28/28 (12, 8, 8); both checks repeated identically. This verifies
copy integrity only, not a new scientific measurement or model result.
[Receipt](results/numeric-supplement-answer-check-development-2026-12-25.json).


### Take just the new measurements away as a worksheet

After the person reviews the exact plan, use its reviewed SHA-256
fingerprint (shown by the answer checker or computed from the saved
plan itself) to export a separate local folder.

```sh
agentic-automl export-numeric-supplement-sheet \
 --original partial.csv --plan supplement.json \
 --confirmed-plan-sha256 "$REVIEWED_PLAN_SHA256" --output new-measurements
```

The small worksheet contains only selected new record numbers, named
numerical measurements and blank answer cells. Old answers, group
IDs, unrelated fields and evaluation roles are left in the original
file. Fill only the answer cells. To combine separately completed copies:

```sh
agentic-automl import-numeric-supplement-sheet \
 --original partial.csv --plan supplement.json \
 --confirmed-plan-sha256 "$REVIEWED_PLAN_SHA256" \
 --sheet lab-a.csv --sheet lab-b.csv --output checked-new-answers
```

Repeat `--sheet` up to eight times. Blank cells never erase an answer.
Different nonblank strings at the same original position require a
decision, even if they represent the same number. Identical input files
do not add evidence. The new folder contains a merged small worksheet,
a full answered copy, and a manifest showing old and new counts and
fingerprints. Original files remain untouched. CSV formatting may be
normalized but decoded original fields are preserved. No fitting occurs.

In the historical acoustic replay the supplemental sheet was 1,278
bytes rather than the 45,703-byte mixed table; it contained only the
28 requested new rows. Three compatible copies with five overlapping
answers merged to 28/28, preserving all 25 old answers; reversing the
order with a repeated identical sheet produced identical output. Two
copies yielded 20/28 without training. The complete answered CSV
matched the direct answer-check replay byte for byte.
[Receipt](results/numeric-supplement-worksheet-development-2026-12-25.json).


### Train after the supplemental answers are complete

Review the returned counts: old answers will be used only for fitting,
along with the new fitting answers. New selection and review records
stay in their original distinct groups. If any of the requested new
answers are missing, the fitting command stops without an output folder.
Use the exact fingerprints from the reviewed answer check (including
the check within a worksheet import manifest):

```sh
agentic-automl run-numeric-supplement \
 --original partial.csv --plan supplement.json \
 --answered checked-new-answers/answered.csv \
 --confirmed-plan-sha256 "$REVIEWED_PLAN_SHA256" \
 --confirmed-answered-sha256 "$REVIEWED_ANSWERED_SHA256" \
 --output my-supplemental-model
```

The separate local bundle contains the selected numerical predictor
and report plus the original zero-based fitting, validation and review
record positions in `split.npz`. `prior_fit` lists the previously recorded
answers. The same fixed inexpensive model menu and selection rule as
the other numerical workflow are used. Review answers are excluded
from all fitting and selection arrays. No retry, new measurement or
upload is started automatically. Use the ordinary `predict-numeric`
inference command with this trusted bundle. For later separate-source
review or model comparison, retain the full original mixed table.

In a historical acoustic replay, 25 previously recorded answers plus
12 new fitting answers were used to train; 8 new records each were used
for selection and review, from 32 fitting groups and one distinct group
each for selection and review. Ridge was selected; review MAE was
2.925 dB versus 3.393 dB for the fitting median reference, and maximum
absolute error was 6.582 dB. Two runs produced identical model,
manifest, split and report bytes; reloading the models produced
identical predictions for 324 other input records. The 8-review-record
single-group result is only a historical development replay, not
a fresh independent test or a measured generalization improvement.
[Receipt](results/numeric-supplement-training-development-2026-12-25.json).

### Examine a supplemental model on other records

Use the ordinary `check-numeric-model`, `check-numeric-input-range` and
`compare-numeric-models` commands. For the supplemental model's pool
argument, provide the **full original mixed CSV**, not the completed
copy, small worksheet, or only the records used to fit. Its exact
fingerprint must match the saved plan, and the plan and answer counts
must agree with the saved report. These checks are file consistency,
not a signature or proof of training provenance.

The same overlap protection applies to every original record, even
unmeasured and unrequested ones. Matching measurement vectors or
configured sample groups stop review before either predictor is loaded;
nothing is silently removed. For comparisons with an earlier
all-blank-plan model, give each its own original pool.

Historical acoustic replay on the previously inspected 324-record
review (22 condition groups, disjoint from both full original tables):
the earlier 12-fitting-answer Ridge reported 4.1146 dB MAE and
19.5488 dB maximum absolute error. The supplemental 37-fitting-answer
Ridge reported 4.1104 dB MAE and 20.0797 dB maximum error. The earlier
model was closer on 173 records, the supplemental model on 151, with
no ties. The tiny reduction in mean error (0.0042 dB) and worse largest
error do **not** establish an improvement from extra measurements;
the fitting and selection sets also differ. Both bundles stayed
byte-identical and reversing the comparison reversed the counts.
Range checking found no records beyond any original column range,
despite the substantial errors. This is a development replay,
not an independent scientific evaluation.
[Receipt](results/numeric-supplement-review-development-2026-12-25.json).
