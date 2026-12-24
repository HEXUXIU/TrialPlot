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
