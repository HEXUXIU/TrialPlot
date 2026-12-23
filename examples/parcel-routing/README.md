# Your first local CSV trial

Try the entire workflow on **invented** parcel measurements. The goal is to predict a routing label (`standard` or `oversize`) from two numeric columns. These labels are made up for this tutorial; the reported score is not evidence that the model can route real parcels.

Not sure whether your Python environment is ready? From the repository root,
run `python -B -m agentic_automl.doctor` with the Python you intend to use.
The check works from the checkout even before installing TrialPlot's dependencies.
It checks Python and dependency imports; it does not install anything, read
your data, open a saved model, or start training. If setup is needed, follow
the [local installation steps](../../skills/trialplot-onboarding/SKILL.md#set-up).
Imported packages are local code, so only run the check in an environment you trust.

With TrialPlot installed and your virtual environment activated, run from the repository root. No network access is needed for these three steps:

```sh
python -m agentic_automl check-csv --csv examples/parcel-routing/training.csv --target route
python -m agentic_automl run --goal "Route invented parcels" --csv examples/parcel-routing/training.csv --target route --budget 16 --learners logistic --output runs/parcel-demo
python -m agentic_automl predict --model runs/parcel-demo/model.joblib --csv examples/parcel-routing/unlabeled.csv --trust-local-model
```

1. Preflight reports 32 input records, two classes, and the available training-label budget. It writes nothing.
2. The run saves a local bundle in `runs/parcel-demo`. Open `report.json` to see the result, `model-manifest.json` for the prediction input schema, and `split.npz` for the split indices.
3. Prediction prints two labels, in the same order as the two records in `unlabeled.csv`. The prediction file has the same ordered feature columns without the routing label.

To try your own data, start with a copy of these CSVs and replace the invented measurements and labels. Pick a budget inside the range returned by preflight and a new output folder. Only load models you created and trust: Joblib files can execute code.

## Check a few examples you care about

Add a column with what you think the model should answer. The examples below are
invented and separate from the tutorial's training CSV. Keep the feature column
names in the same order. Use your own new examples to avoid simply checking
whether the model remembers what it saw. If a header is rejected, compare
the feature names and order with `input_columns` in your model's
`model-manifest.json`. Keep the answer column for `check-model` and name it
with `--target`; leave it out for `predict`. TrialPlot does not drop or
reorder other columns automatically.

```sh
python -m agentic_automl check-model --model runs/parcel-demo/model.joblib --csv examples/parcel-routing/review.csv --target expected_route --trust-local-model
```

This reports counts and the first 20 mismatch record numbers (first data record
is 1). It checks the actual exported rule without refitting or writing files.
It also counts distinct inputs, extra copies of an input, and distinct inputs with
conflicting expected labels. Repeated examples still count in the score; if the
same input has two expected answers, check the labels or look for a missing
measurement that would distinguish them. When answers conflict,
`identical_input_limit` shows the most rows that any rule giving identical
inputs the same answer could match. It is a ceiling for this table, not a
score or a guarantee. This does not compare the examples to
the training data or establish future performance. Add `--locate-conflicts`
to find up to 20 conflicting pairs in your own file: each pair is the first
record for those measurements and the first record that disagrees with it.
Only record numbers are shown, not measurements or labels. These numbers
exclude the header and count a quoted multi-line record once.

## Review a proposal before starting

```sh
python -m agentic_automl draft-csv --goal "Route invented parcels" --csv examples/parcel-routing/training.csv --target route --output runs/parcel-first > parcel-draft.json
```

The draft tells you how many existing labels the trial would use and how many
examples are set aside for its checks. The `example_accounting` section
separates the file's labeled records, repeated inputs skipped, and training
pool records not covered by the chosen budget. Records are not necessarily
separate parcels; if you specified a group column, the draft also shows how
many groups are in each split. It neither trains a model nor creates an
output directory. For this example the proposal uses 18 training labels
and holds back 7 examples for validation and 7 for the final check. Open
`parcel-draft.json` to review. Only run a draft you just created locally and
reviewed; don't use a draft sent to you by someone else. If it matches the
trial you want, run its exact arguments using the same Python:

```sh
python - <<'PYTHON'
import json
from pathlib import Path
import subprocess
import sys

draft = json.loads(Path("parcel-draft.json").read_text(encoding="utf-8"))
subprocess.run([sys.executable, "-m", "agentic_automl",
                *draft["run_arguments"]], check=True)
PYTHON
```

If a draft stops for too few examples, the message says how many answer
categories are short and how many distinct labeled examples would clear
that minimum. It does not print the answers. Clearing the minimum is
not evidence that the model will work, and grouped data may have
additional requirements.

For another CSV or a new output folder, make a new draft. The command above
keeps both checks from the reviewed draft: the exact CSV bytes and which
records are set aside for training, validation, and final checking. If either
changes, make a fresh draft and review it before running. Matching checks
do not prove authorship, consent, or identical training across environments.
Keep the draft local if it contains private goals or paths.

### Agree on what counts as good enough

If each label matters equally, add `--min-balanced-accuracy 0.8` to the
draft for an 80% minimum: first find the fraction correct for each label,
then average those fractions. The draft records the agreement without a
score. The reviewed run checks it on held-back examples, not examples used
for choosing the model. Not meeting the goal will not rerun training or
block export. If one mistake matters more, use the separate limits below.

### Agree on which mistakes matter before starting

For the fictional parcel table, add
`--positive-class oversize --false-negative-cost 3 --max-misses 0 --max-false-alarms 2`
to the draft command. This prioritizes catching oversized parcels and records
two separate limits for the final batch. The draft shows the agreement and
starts nothing. If it looks right, its `run_arguments` carry those choices to
the run. The report checks the limits after training; an unmet limit does
not trigger another try. The draft includes the selected label and file
paths, so review it before sharing.

### Make validation limits mandatory

If the rule must meet both limits **on the examples used to choose it**,
add `--validation-max-misses 1 --validation-max-false-alarms 2` together
to the draft or run command, along with the positive class and cost ratio.
TrialPlot fits the same model, then selects the lowest-cost cutoff among
those meeting both counts on the validation batch. If none meets both,
it stops without a final score or model bundle. It reports the fewest
misses possible while keeping the false alarm limit, and the fewest
false alarms possible while keeping the miss limit, for the selected
model on this batch only. Neither is a recommendation to change a limit.
It does not relax the limits, retry training, or guarantee future counts.

Use `--max-misses` and `--max-false-alarms` separately if you want to check
the final batch. Those flags remain report-only even when validation limits
are set. Counts apply to their respective batches, not to arbitrary
future workloads. A draft does not fit or check feasibility.

### Check a fresh installation

From a checkout with TrialPlot installed, run `python scripts/smoke_installed.py`
from the checkout root. It uses a separate temporary folder and imports the
installed package, not the local source. It runs the draft, training, export,
prediction and example review on the fictional files here, then removes its
temporary output. Python socket access is blocked during the run. This is a
smoke check for the installed path, not a model-quality benchmark or a
guarantee that dependencies can be installed without internet access.

### Leave identifiers or notes out of training

If your table includes columns you don't want the model to see, such as a
parcel ID or a note written after the answer was known, add
`--ignore-column parcel_id --ignore-column internal_note` to the check or
draft. Use your exact column names. The draft shows the choices and passes
them to the reviewed run. No input file is edited; the saved model expects
only the feature columns listed in its manifest. Ignoring a column is not
a substitute for using a group column to keep repeated measurements of the
same item together. It does not detect other ways an answer could leak.

### Count groups without making a split

If your CSV has several readings from one physical sample or batch, you
can ask how broadly each answer is represented before attempting a split:

```sh
python -m agentic_automl check-csv --csv my-readings.csv \
  --target answer --group-column sample_id --group-summary
```

This counts distinct examples after removing exact copies and reports
how many groups the least represented answer occurs in, plus the
number of answers below the minimum. It prints no actual group IDs
or answers. Use a column that really identifies batches or samples;
the command cannot decide what a group means in your project.

This is a read-only count, even if a full check cannot split the
file. A large number of repeated readings in one group does not
supply more groups. Clearing the count minimum is necessary but does
not prove there is a usable split; run the normal check separately.
No training, splitting, uploads, or writes are done by the summary.

### Compare two models on the same fresh examples

If two versions use the same feature columns, order, types and target
labels, compare them on one labeled CSV neither used to train or choose
its settings. Load only models you created and trust (Joblib uses
pickle):

```sh
agentic-automl compare-models --first runs/first/model.joblib \
  --second runs/second/model.joblib --csv fresh-review.csv \
  --target expected_route --trust-local-models
```

The report counts answers both matched, only the first matched, only the
second matched, and neither matched. It gives the same counts and sample
sizes per anonymous class (first model's saved class order). Each model
uses its saved prediction rule. The command reads one copy of the CSV,
doesn't train or change model files, and doesn't decide which model is
better. Repeated rows count separately; don't mistake repeated readings
for independent evidence. A class with no examples tells you nothing about
that class. Separate incompatible schemas or labels are rejected instead
of silently comparing different inputs.

Add `--locate-differences` if you want to find examples in your own file.
The report gives totals and up to 20 record numbers for each list: where
the models gave different answers, where only the first matched,
where only the second matched, and where both missed the expected
answer. The different-answers list can overlap any of the other lists.
The two one-sided lists and the shared-mistakes list are disjoint. Record 1 is the first record after the header, not necessarily
a physical line number. No row contents, expected labels, or model
answers are printed. Leave the flag out for the aggregate-only report.

If the same measurements have different expected answers, add
`--locate-conflicts` (with or without `--locate-differences`). The separate
`input_evidence` section reports repeats and up to 20 conflicting record
pairs without exposing inputs or labels. When answers conflict, it shows
how many rows any rule that always gives equal inputs the same answer
could match at most. Scores still count all rows; this ceiling only
describes the table you supplied, not real-world performance.

### Walk through a disagreement

To see a disagreement with no private files, train two small models on
the same invented training examples. Use new output folders. From the
repository root:

```sh
for learner in logistic extra_trees; do
  python -m agentic_automl run --goal "Route invented parcels" \
    --csv examples/parcel-routing/training.csv --target route \
    --seed 17 --budget 16 --batch-size 16 --strategy random \
    --learners "$learner" --output "runs/parcel-compare/$learner"
done
python -m agentic_automl compare-models \
  --first runs/parcel-compare/logistic/model.joblib \
  --second runs/parcel-compare/extra_trees/model.joblib \
  --csv examples/parcel-routing/comparison.csv --target expected_route \
  --trust-local-models --locate-differences
```

The [12 comparison records](comparison.csv) do not repeat any of the
training table's measurement pairs. The invented expected answer is
`oversize` when length plus width is at least 40, and `standard`
otherwise. That rule only labels this exercise; neither model is
given the rule. The examples deliberately include borderline
measurements, so neither their scores nor their error rates estimate
real parcel routing performance.

In two Linux reruns (NumPy 2.3.5, scikit-learn 1.8.0), both models used
the same 16 training records and the comparison report matched
byte-for-byte. The two answers disagreed on records 4, 7, 8, 9 and 12.
Only logistic matched record 7; only Extra Trees matched records
4, 8, 9 and 12. Both missed record 10, which would never appear
in a list of disagreements alone. To find it, count from the first data record,
not the header. The two model files and review CSV were unchanged
by the checks.

### Check a copy of your exported folder

If you move the folder to another environment with TrialPlot installed,
check it before loading the model:

```sh
agentic-automl check-bundle --bundle runs/parcel-routing
```

The checker uses distribution versions installed in the current Python
and the model fingerprint stored in the folder's manifest. It does not
deserialize the model or run predictions. A changed fingerprint or a
version difference exits with code 2 and explains which check failed.
For mismatched components, the report places the recorded version beside
the installed version. A missing or unrecognized value is shown as null.
No packages are installed or changed.
If you also supplied `--csv`, the bundle report still appears but the
table stays unopened until the model copy and environment checks pass.
Older bundles can report `not_recorded` for the fingerprint: the file
exists but there is no expected fingerprint to compare. This also exits
with code 2, without opening the next table. Use the original export
with a recorded fingerprint if you want to verify your copy. The checker
does not create a fingerprint for an old model or change the model.

Matching the manifest is not proof of origin or safe deserialization.
Both files could have been replaced; the command also does not verify
the machine platform or model accuracy. Never load a model you did not
create and trust. If the TrialPlot environment itself cannot import its
dependencies, start with `python -m agentic_automl.doctor`.

### Use your own model in another environment

Keep your full run folder if you want its report and split record. For
prediction alone, the tested handoff is just `model.joblib` and
`model-manifest.json` together. The new environment also needs TrialPlot,
its dependencies and an input CSV with the saved feature names and order.
You do not need to bring the original training CSV or refit the model.
The manifest can include private column names; review it before sharing.

1. In the destination environment, run
   `agentic-automl check-bundle --bundle path/to/copied-model`. If the
   bytes differ, make a fresh copy; if versions differ, set up a separate
   environment rather than changing system Python. For legacy exports
   with no recorded fingerprint, this check cannot verify the copy. If the
   manifest repeats a field, copy the original export instead of choosing
   one of the two values by hand.
2. For an export you created and trust, run
   `agentic-automl predict --model path/to/copied-model/model.joblib --csv new-inputs.csv --trust-local-model`.
   Try a few inputs with known answers before relying on it.

The repeatable handoff smoke check, from the checkout root:

```sh
python scripts/smoke_bundle_transfer.py path/to/maker/bin/python path/to/reader/bin/python
```

Both launchers must come from separate environments with the same installed
TrialPlot wheel and dependency versions. To create them from a populated
cache, use the [offline setup steps](../../docs/local-setup-with-uv.md).
The check ran twice on one Linux x86-64 machine with two fresh CPython
3.13.5 environments and the pinned example dependencies. Both returned
the same two labels (`standard`, `oversize`) after removing the temporary
source export. An altered copy was rejected with exit code 2 before any
attempt to load it. Python socket calls were blocked during the workflow.
This checks the handoff, not model quality or portability across OS,
architecture, or dependency versions.

### If a column never changes

The preflight and draft can report how many feature columns have the same
value in every row eligible for training. For example, if every parcel
was weighed on the same scale, the scale ID cannot help distinguish those
examples. The check does not name the columns, look at held-back features
for this warning, or remove anything. It ignores the answer column and any
columns you have excluded. If you meant to collect examples from different
scales, check your source data before training. A varying column is not
necessarily useful, and a column with one value here might vary later.

### Check a new prediction table before opening the model

```sh
agentic-automl check-bundle --bundle runs/parcel-demo --csv examples/parcel-routing/unlabeled.csv
```

Adding `--csv` applies the same input parser as prediction, using only the
column names, order and types recorded in the export. Keep the answer
column out. The check reports row and column counts, not input values.
It returns code 2 if the input cannot be read or parsed against the
recorded schema. No predictions are run and the model is not deserialized.
A format match does not check measurement units, learned categories,
the origin of the file, or the accuracy of the model.

### If an input seems to give away the answer

Preflight can flag an input whose values match answers one-to-one in the
training pool, even if the answers have been renamed. It reports the
number of such columns and the first 20 positions in the ordered input
list (starting at 1, excluding the target, group and ignored columns).
The draft repeats the advisory without changing the run.

The separate `repeated_answer_lookups` advisory covers a small set of
repeated codes that each point to one answer, even when several codes
point to the same answer. For example, two different return statuses can
both mean “review required.” The check only flags columns with at most
16 values, each seen at least twice in the training pool. It does not
flag a unique order ID as a lookup or expose the values.

For example, if a code is recorded only after the review, it cannot be
an input for deciding which parcels to review. Check when a suspected
field is available and use `--ignore-column` explicitly if the field
should stay out. This check does not use held-back rows, inspect
near-matches or combinations of fields, or establish leakage on its own.
A missing warning does not establish that a table is suitable.

### Count blank cells before choosing what to do

```sh
agentic-automl check-csv --csv examples/parcel-routing/training.csv --blank-column length_cm
```

This local preview reports two numbers: CSV records (excluding the header)
and records where the named column is empty or contains only whitespace.
It does not deduplicate, split, train, or change the file. Zero and written
markers such as `na` and `?` are not blank cells. If your equipment writes
its own marker for “not measured,” check what the marker means before
deciding how to train. A count is not a training-readiness check.

If you recognize a written marker, you can count it **separately** without
changing what training accepts:

```sh
agentic-automl check-csv --csv examples/parcel-routing/training.csv --blank-column length_cm --also-count-marker=-999
```

The optional third number, `marker_rows`, counts text matches, after
trimming whitespace. Matching is case-sensitive and does not convert
text to numbers: `-999` and `-999.0` are different. The count doesn't
imply any meaning for either value or change a sample's eligibility.

## A perfect small result can miss the decision boundary

Try this separate, deliberately difficult [eight-parcel table](edge-review.csv).
In this exercise only, agree on an explicit rule: length plus width of at
least 40 cm means oversize. The rule also happens to agree with all 32 of
the tutorial's original labels, but those examples do not pin down the
rule. The new table has four answers at 39 cm and four at 40 cm, with no
exact measurements repeated from the original table. These are invented
boundary cases, not a sample of real packages or a carrier's rule.

From the repository root:

```sh
python -m agentic_automl run --csv examples/parcel-routing/training.csv \
  --target route --goal 'Route parcels' --budget 16 --batch-size 8 \
  --learners logistic --output runs/parcel-boundary
python -m agentic_automl check-model --model runs/parcel-boundary/model.joblib \
  --csv examples/parcel-routing/edge-review.csv --target expected_route \
  --trust-local-model
```

In the checked run, the model matched **7 of 7** held-back tutorial
examples and **4 of 8** of these edge cases: records 3–6 disagreed, two
in each direction. Examining the challenge didn't change the saved
model. If the real decision is already an exact threshold like this,
use the rule directly. If it isn't, ask the project owner for examples
near the decisions that matter. Don't quietly change the goal, and
don't use an examined challenge again as a final blind test.

## If you have measurements but no answers yet

The invented `first-answers.csv` has 12 different measurements and
an empty answer column. Try asking for four examples to look at first:

```sh
python -m agentic_automl plan-labels --csv examples/parcel-routing/first-answers.csv --answer-column route --feature-column length_cm --feature-column width_cm --budget 4 --method representative
```

This is an experimental local suggestion, not a training run. It
prints the data record numbers (starting at 1, after the header) and
physical starting line numbers, so you can find those examples in the
exact file. It does not output measurements or fill in answers. Use
`--method uniform` if you would rather choose a random sample without
favoring representative regions. Neither option guarantees that rare
cases are included. If two measurements are identical, the command
stops and asks you to clarify whether they are separate samples.

Only use a candidate pool, not your held-back evaluation examples.
Keep samples from the same real object together before asking for
suggestions; the command does not know sample groups. The pool must
have wholly empty answers, 1–64 explicitly named numeric measurement
columns, up to 20,000 rows and a request of 1–200 answers. Column
names outside the chosen measurements are not fed into selection.
Review the suggested rows before manually recording answers in a copy.
The next section checks your manually answered copy. There is not yet an automatic partial-answer import or resume flow; the training example above uses a fully labeled table.

### Return after filling in some answers

Save a local plan, keep the original unanswered file unchanged, and
make a separate copy before editing the suggested answer cells.

```sh
python -m agentic_automl plan-labels --csv examples/parcel-routing/first-answers.csv --answer-column route --feature-column length_cm --feature-column width_cm --budget 4 --method representative > first-answer-plan.json
cp examples/parcel-routing/first-answers.csv my-answers.csv
# Fill in some or all of the four suggested answer cells in my-answers.csv.
python -m agentic_automl check-label-answers --original examples/parcel-routing/first-answers.csv --csv my-answers.csv --plan first-answer-plan.json
```

The check counts completed and remaining record numbers without
showing their answers. It verifies the unchanged source fingerprint,
replays your own locally generated proposal, and compares the copy's
non-answer fields and row order. If the copy contains an answer for
a different record, or any non-answer value/record is changed, it
stops rather than silently assigning the answer to the wrong sample.
Formatting changes that preserve parsed CSV values are okay. Only
use plans you generated and reviewed yourself; older suggestions
without settings need a fresh plan. Column names are included in the
plan; review them before sharing it.

This is presence and identity checking, not judging whether the
answers are correct, deciding what to collect next, importing them
into training, or running a model. You can stop with any number
completed, including zero.

### Keep just the answers you have chosen to provide

After reviewing the check, you can explicitly create a separate local
table containing only filled, suggested records and the measurement
and answer columns you named when planning:

```sh
python -m agentic_automl export-label-answers --original examples/parcel-routing/first-answers.csv --csv my-answers.csv --plan first-answer-plan.json --output checked-answers.csv
```

Nothing is exported by the check alone. The export repeats the same
checks on file snapshots; the new CSV keeps exact cell text in source
record order, with the named measurement columns in proposal order
and the answer last. Other columns are omitted. Empty results and
existing destinations are refused. Use a destination directory that
supports atomic hard links; the command does not fall back to
overwriting on other filesystems. Review the exported data before
sharing it. It contains your answer text verbatim, not values made
safe for opening in a spreadsheet (untrusted text may be interpreted
as a formula).

This labeled subset does not itself establish that the answers are
correct or sufficient to train a model. Do not treat examples chosen
for labeling as an independent final evaluation set. No model is
trained, and no later trial starts automatically.

### Check that the planned review does not reuse the candidate pool

Before training anything, keep the review examples in a separate
table. Compare them to the **entire** original candidate pool (not just
the two exported answers):

```sh
python -m agentic_automl check-review-separation --pool examples/parcel-routing/first-answers.csv --review my-future-review.csv --feature-column length_cm --feature-column width_cm
```

The command reads named numeric measurements in both local tables and
reports counts of exactly matching parsed vectors, repeated vectors
within each table, and the file fingerprints. Column order may differ.
If the same physical specimen or parcel can have several measurements,
give it a stable matching ID and name the same ID column in both
tables with `--group-column`. Group names are compared as trimmed,
case-sensitive text, and shared groups are counted even when
measurements differ. Missing or blank group IDs are refused rather
than silently assuming independence. No labels or measurement values
are printed.

An overlap or repeated measurements produces a review-needed JSON
result and exit status 2; it does not remove any examples. A result of
`no_exact_matches_found` means only that the supplied columns have
no exact matches, **not** that the data are independent, representative,
correctly labeled, or safe to use as final evaluation. Two measurements
of the same object can differ without a shared ID; two distinct
objects can legitimately have identical measurements. Confirm which
one applies before running a trial. The command never starts training,
changes files or seals a test set.

When the check finds a shared measurement, group, or repeated measurement,
rerun it with `--locate-overlaps` to see which records to inspect in each
table. Record numbers start at 1 after the header; line numbers point to
each record's physical starting line, including after multiline quoted
cells. The lists contain affected records and reasons, not matching pairs
or raw measurements, group IDs, or answers. They apply only to the
fingerprinted file versions in the result. Even if thousands of records
match each other, each affected record is listed just once. Nothing is
deleted or retrained automatically.

If the review table already contains its final expected answers when
you inspect it, keep the `review_sha256` from the separation result.
Later, explicitly pass that fingerprint to either `check-model`
or `compare-models`:

```sh
python -m agentic_automl check-model --model my-trial/model.joblib --csv my-future-review.csv --target route --trust-local-model --expected-csv-sha256 "$REVIEW_SHA256"
```

Set `REVIEW_SHA256` to the 64-character lowercase fingerprint first.
A modified file (including changed answers or formatting) stops before
a model loads or any score appears. A match scores the same bounded
snapshot of bytes that was checked, not a later reread of the file;
the report includes that fingerprint. If you added answers after the
original inspection, inspect the completed file again and use its new
fingerprint. This is a file-version check only: it does not prove the
review samples were independent, their answers were not consulted
during training, or the models are trusted. The usual explicit
model-trust flag is still required. The command does not edit files,
train, or automatically choose a winner.

### Continue without asking for answers you already provided

If you already answered some candidate records yourself, keep that
partially answered file intact as the source for the next suggestion.
There is no need to remove the existing answers or purchase them again.

```sh
python -m agentic_automl plan-labels --csv my-answers.csv --answer-column route --feature-column length_cm --feature-column width_cm --budget 2 --method representative --continue-existing > next-plan.json
```

If the answers came from a previous TrialPlot suggestion, prefer
the following command instead. It verifies that the full answered
copy still matches that suggestion before proposing another batch,
and inherits the exact earlier answer and measurement columns:

```sh
python -m agentic_automl plan-next-labels --original examples/parcel-routing/first-answers.csv --csv my-answers.csv --plan first-answer-plan.json --budget 2 --method representative > next-plan.json
```

The previous source, plan and full answered copy are required.
A changed prior answer, an edit to a measurement or note, an
off-plan answer, or a mismatched previous plan stops the command.
The next proposal uses precisely the bytes that passed the check,
not a second read of the file. It returns the same version 2 format
as the manual continuation. Keep the earlier source and plan for
each batch; checking one step does not authenticate all earlier
history or prove the answers correct. If you already have a partial
table without a previous TrialPlot plan, the first command above
is still available. Neither command fills answers, edits files or
starts training.

Here the budget is **two new answers**, not two in total. The option
is explicit: without it the first-answer command still refuses a
mixed table. Existing answer text is not used to rank the records.
The representative method clusters only the still-blank measurements;
it is not yet an active classifier or a marginal-coverage model,
and it can still miss unusual examples. Repeated numeric measurement
vectors remain refused until their identity is clarified.

Create a separate copy of the partial source, edit only suggested
blank answer cells (you may fill fewer than two), and use the same
`check-label-answers` and `export-label-answers` commands with
`--original my-answers.csv --csv next-copy.csv --plan next-plan.json`.
The continuation plan has version 2; the old first-answer plan and
its existing checks remain version 1. Changing or removing a prior
answer is refused, as are changed non-answer cells or unreviewed new
answers. If a previously provided answer needs correction, revise the
source separately and generate a fresh plan.

The check reports the number of retained earlier answers and the
newly completed/remaining suggestions. Export, when explicitly
requested, creates a new file with **all the retained earlier answers
and any new checked answers**, in source order, using only the named
measurement/answer columns. It can export the retained answers even
if none of the new suggestions are filled yet. The source, edit copy
and plan are unchanged. No training or automatic next batch starts.
These answers have not been judged correct or independent.

For a small numeric pool with some answers already present, you can
also explicitly choose `--method marginal-coverage --continue-existing`.
This experimental option tries to cover parts of the measurement
space that are not already well represented by an earlier answer.
It standardizes the entire pool and greedily chooses each new record
to decrease total distance to the nearest answered or suggested
record. It uses existing answer **positions**, not answer values.
Unlike the remaining-centers option it accounts for previous
selections. The seed is stored in the proposal but does not change
this deterministic geometric rule.

To bound the local work, this option allows at most 2,000 total
candidate records and 40 new answers; the full distance array is at
most 32 MB (not the program's peak memory). Larger inputs or batches
are refused rather than silently changing the method. Ordinary
uniform and representative suggestions retain their existing limits.
A coverage gain is not a guarantee of correct answers or model quality;
the [development results](../../benchmarks/active-learning/PENDIGITS-FACILITY-CONTINUATION.md)
are mixed, and no product default changed. The same proposal replay,
prior-answer preservation and explicit export checks apply.
