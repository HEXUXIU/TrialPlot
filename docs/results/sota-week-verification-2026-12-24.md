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

## 00:30 checkpoint: first bounded numerical training and handoff

The independent experimental `run-numeric` accepts a reviewed
`check-numeric-target` JSON snapshot and an explicit training budget.
It checks that the draft still exactly matches the supplied file and
split before fitting. A fixed median reference, standardized Ridge and
32-tree ExtraTrees are evaluated on the same validation examples; select
by minimum validation MAE, then score the selected model and reference
on the held-back review set once. No retry or selection is driven by
review errors. Export creates a separate numerical-only bundle.
`predict-numeric` requires explicit trust, verifies model fingerprint
and library versions before loading, then reads only named ordered
numerical measurement columns. It is not a classifier.

On the same 768-row public simulated Energy Efficiency geometry split
from the previous checkpoint: 48 acquired training records out of 512,
128 validation answers, 128 separately reserved review answers; 464
other training-pool records were not fitted. All original outcomes
were parsed during validation, not purchased or newly obtained.
Validation MAE median 7.231875, Ridge 5.405203, ExtraTrees 6.237011;
Ridge selected. Review MAE 4.773288 and RMSE 5.254499, compared with
median MAE 14.034453 and RMSE 14.592939, in the supplied response scale.
Independent recount from exported predictions matched the reported
errors exactly. Two separate source runs produced byte-identical
reports and model bytes.

Fresh Linux virtual environment installed a local wheel with no
dependency resolution. Wheel SHA-256:
`34bd725d5aa5e0ac068b553add9680795cb154b28f73d241472f0e884e351c15`.
An installed run outside the checkout, with Python socket events
denied, produced the same report and model bytes. The exported model
SHA-256 was
`7dedbd95621c24ca5f97de1e675f43363d079d4e28bb2d665765ee12ad358ed8`.
The numerical model and manifest alone (972 + 562 bytes) were copied
into a separate local folder; an installed prediction of 128 records
reproduced the source predictions byte for byte. No original training
table was supplied to the prediction command.

Twelve numerical tests (five new training/handoff tests) and five
light CLI tests passed, including changed review-only outcomes
preserving validation and model bytes on a new draft, draft/split
integrity, invalid budget, model-file tamper and dependency mismatch
before deserialization, missing trust flag, invalid feature schema
and explicit overflow rejection. Full classification regression has
not been rerun after the numeric feature; classification code path
was left alone. The model selection is deliberately bounded and
uniform, not an autonomous general regression optimizer. This is
real archived simulated data, not operational building performance
or SOTA evidence.

## 01:00 checkpoint: directional error in the actual numerical report

The numerical review now records prediction-minus-answer mean, largest
absolute error and above/below/exact counts for both selected and fixed
median predictors. Their existing MAE/RMSE are computed from the same
predictions; validation and model selection remain unchanged. Exact
matches are numerical equality, not a user-approved tolerance.
Mismatched shapes, empty inputs and nonfinite numbers fail closed
rather than silently broadcasting or counting invalid comparisons.

Replayed the same public Energy Efficiency geometry split, seed 17 and
48 training records. In the 128 reserved records, Ridge overestimated
128/128, mean signed error +4.773287943 and max absolute error
13.091372060. The fixed median underestimated 128/128, mean signed
error -14.034453125 and max absolute error 18.785. Independent recount
from the persisted predictor and original records matched. Both
existing error metrics, all validation scores, selected recipe, and
all old report fields except explanatory prose were identical to the
00:30 run. Model file, manifest and split archive were byte-identical
(model SHA-256 7dedbd95621c24ca5f97de1e675f43363d079d4e28bb2d665765ee12ad358ed8).
No extra fitting, adjustment or retry used reserved outcomes.

All 14 focused numerical tests passed, including mixed, all-positive,
all-negative and zero errors, signed zero, count denominators,
nonfinite values, empty arrays and shape mismatches. Full classification
regression has not yet been rerun since adding numerical training.
This is a descriptive aggregate for an already inspected development
split, not a newly independent review or a SOTA/real-building claim.

## 01:15 checkpoint: complete regression and installed numerical workflow

Source revision `c5f69d47e84aeba01376b1e51e6bd519706fa183`:
174 product tests (591.679 s), 150 agentic benchmark-tool tests
(19.984 s), 52 active-learning tests (12.486 s), and 3 local-workflow
tests (0.059 s) all passed, with single-thread BLAS/OMP limits.
Total 379 tests across four independently invoked suites; times are
observed elapsed times with overlapping suites, not benchmark speedups.

The new `scripts/smoke_installed.py --numeric-only` builds its own
fictional 40-row table, checks draft snapshot refusal, acquires 16
training answers, and checks group separation. It copies only the
model and manifest to a separate folder, removes the temporary training
table and draft, and predicts five reserved fictional records. An
independent arithmetic recount verifies MAE, RMSE, signed mean error,
max error and directional counts; missing trust and an altered
portable model are refused. The original export is unchanged.

Built a local wheel without index or dependency resolution:
SHA-256 `c4b7d84d51a5535078883f222bd3e88e7aadbd53d7a27ede9602b3d6d8f2b510`.
Installed into a fresh Linux Python 3.12 venv using existing system
dependencies, verified that the imported TrialPlot package was inside
the venv, and ran outside the checkout. Numerical-only smoke passed
in 9.217 s; full installed smoke (including the new numerical check,
existing classification and label-workflow checks) passed in
171.397 s; header-only passed in 0.276 s. Python socket events were
denied in each CLI subprocess (not an OS-level isolation guarantee).
These tests are product correctness/installation evidence, not a model
quality benchmark, cross-platform guarantee, or SOTA result.

## 01:30 checkpoint: optional owner-set numerical review limits

The read-only numerical draft accepts an optional maximum mean
absolute error and/or maximum individual absolute error. Limits must
be finite nonnegative numbers in the submitted answer scale. The run
replays the draft and reports each observed value against its saved
limit after validation-only selection; equality meets a limit. An
unmet limit still exports the model and evidence, without an automatic
retry, adjustment or rejection of the user's idea. No limit is set or
inferred by default. Editing a draft is not signed authorization.

Replayed the already inspected public 768-row Energy Efficiency
development case, explicitly using illustrative thresholds 5 (mean)
and 10 (largest). Observed mean 4.773287943 met its illustrative
limit; largest 13.091372060 did not. Overall not met. These limits
were chosen for demonstrating behavior after earlier results were
known, not a prospective test or domain recommendation. The default
report was byte-identical to the 01:00 run. With limits, every old
field except the new limits and acceptance block remained equal;
model, manifest and split archive were byte-identical in both cases
to the previous run. No labels or selection were changed.

All 18 numerical tests and 5 light CLI tests passed. New tests cover
individual/both limits, equality, zero, unmet and met criteria,
nonfinite/negative/invalid types and unknown draft keys before
fitting. New installed numerical-only smoke (9.264 s) independently
checks the saved fictional limits and prediction error recount as
well as transfer and tamper refusal. Local wheel SHA-256
`4ce13d44e2216d992ad4c70827ca6597982329e5c19bad865739c0d9806ac2ba`,
fresh Linux Python 3.12 venv, outside the checkout with Python
socket events refused in CLI subprocesses. The prior checkpoint's
379-test full regression precedes this feature. No model-quality
or SOTA result is claimed.

## 02:00 checkpoint: origin-checked numerical review without fitting

New `check-numeric-model` requires the original trusted export's
report and full original CSV, plus the new labeled numerical
table and explicit trust. It checks the original snapshot and
column roles, the model fingerprint, finite named inputs/answers,
and refuses exact measurement or configured group overlap against
**all original records**, not only acquired records. Repeated
vectors require clarification. Optional expected review CSV
fingerprint binds a previously checked snapshot. Scoring uses
the same validated in-memory rows; it does not reopen the file
after checking overlap. Model version checks precede deserialization.
It reports aggregate errors and the original draft's optional
limits without overwriting, fitting, or excluding samples. Trusted
report consistency is not signed provenance, and exact separation
does not prove scientific independence or consistent units.

Six new numerical tests plus existing tests (24 numerical total)
and 5 light CLI tests passed. Cases include new-group review,
overlap in an unused original row, signed zero, group reuse
despite different measurements, missing/invalid answers, duplicates,
changed original snapshot, inconsistent report roles, changed
review fingerprint, model tampering, and mutation of the input
file between check and prediction (the original checked snapshot
was still used). A new review without configured groups explicitly
reports that group IDs were not checked.

Replayed the same 48-training-record Energy Efficiency illustrative
run from 01:30: all four exported files were byte-identical.
A deliberately invalid attempt to call the original 128 held-out
records a new review was refused before scoring: 128 exact
measurement overlaps, 128 records in shared sample groups, exit 2
and no JSON score. No new real dataset was scored.

The installed numerical smoke uses a fictional 40-row source,
two separately constructed labeled records with new groups,
the public separation command's fingerprint, and then makes a
deliberately overlapping/changed review. The valid check and both
refusals passed; the original export was unchanged. Fresh wheel
SHA-256 `aabd64d0c0c5230d0e2aab9519415d281057f0a1e878c4be0bb561783e50920b`,
Linux Python 3.12 venv with local dependencies, numerical-only
installed smoke 13.321 s, Python socket audit in CLI subprocesses.
This is correctness evidence only; full regression last ran
before this feature, and no new independent science evaluation
or SOTA result is claimed.

## 02:15 checkpoint: concrete repeated-observation bound and sampling

[Concrete Strength development study](../../benchmarks/active-learning/CONCRETE-REGRESSION-DEV.md)
adds a separate real numerical exercise using the official pinned
UCI CSV. 1,030 rows, 992 distinct full input vectors, nine repeated
vectors have differing answers, one same-input answer range
33 MPa. By the triangle inequality, any deterministic predictor
of these supplied inputs has maximum absolute error at least
16.5 MPa on the observed two records; not a future error bound.
The current product refuses repeated measurements before splitting.

The development probe keeps all records, compares row and
exact-ingredient-mixture folds with 12/24/48-record budgets,
eight seeds and three label-free acquisitions. 240 paired cases,
720 acquired sets and 1,440 regressors plus median references.
At 12 records new-mixture Ridge MAE 12.18 uniform vs 10.80
centers (26/40 wins); trees 11.19 vs 11.79 instead. At 48
records trees 7.54 vs 9.53 (centers lose 38/40).
No universally better acquisition, no product default change.
An exact ingredient group is not an independently verified
laboratory batch. Two 29.261/33.311-second replays produced
byte-identical ledgers; 55 active-learning tests passed.
No formal SOTA or engineering-use claim.

## 02:30 checkpoint: read-only mathematical repeat audit

Added `check-numeric-repeats` with explicit target/measurement
roles and optional proposed mean/worst absolute error limits.
The normal numerical draft and repeat-refusal behavior are
unchanged; both commands share the bounded source parser.
The new command provides exact-input repeat counts and mathematical
lower bounds on observed errors (per-vector median for L1,
half largest same-vector answer range for worst absolute error).
All original records count. Exact rational arithmetic on parsed
finite binary64 values avoids overflow of intermediate ranges and
makes comparisons precise; displayed float bounds round down,
not up. A zero displayed bound after subnormal rounding may still
rule out zero error. No fitting or row removal, no group/raw answer
values, no guarantee about future prediction or achievable quality.

Public Concrete Strength CSV: 1,030 records, 992 vectors, 19 repeat
vectors/57 records, 38 excess rows, 9 vectors with conflicting
answers. Independent development audit agreed with both lower
bounds: 0.08465048543689319 MAE and 16.5 MPa largest observed error.
Illustrative proposed 0.08 MAE and 10 worst both impossible on
this exact table, not a prospective task requirement. Existing
Energy Efficiency draft output byte-identical to prior default.
29 numerical and 6 light CLI tests passed; 80 seeded small
integer tables matched exhaustive prediction enumeration for both
exact bounds, signed zero and maximum/subnormal finite cases
checked. No source changes or science imports in audit.

Fresh wheel SHA-256
`f284a0ffdb12b35440bbc73aa751e8b045e2079e3a759a44ec96f20b83a73c1f`
installed offline using local dependencies into a Linux Python 3.12
venv. Outside checkout, blocking scientific-stack imports and
Python socket events, the official Concrete CSV produced a
byte-identical report. No full regression after the latest change;
no quality, field performance or SOTA claim.

## 03:00 checkpoint: whole-mixture interval exploration

[Concrete interval development experiment](../../benchmarks/active-learning/CONCRETE-INTERVAL-DEV.md):
random group-disjoint fit/calibration/review partitions, four seeds
and five folds, two fixed models, two coverage levels. Compare row
residuals with per-group maximum residuals using a finite-sample
order statistic. At 90%, whole-group coverage for Ridge increased
83.61% to 91.22% (full width 36.52 to 45.98 MPa); for ExtraTrees
83.72% to 89.87% (19.37 to 24.04 MPa). The latter missed the
observed coverage requirement, with worst fold 75.58%. Counts
are repeated visits to the same public data, not independent
observations. The conditional exchangeability premise for the
rank bound is not established for future physical specimens.
Two byte-identical 80-pair ledgers, 60 active-learning tests.
No interval predictor added to the shipped local workflow.

## 03:15 checkpoint: explicit choice to keep repeated records

`check-numeric-target --keep-repeated-measurements` preserves each
record and places connected components formed by exact numeric
vector and configured group equality in one partition. The
default still refuses repeats. Signed zero, linked groups across
multiple IDs, transitive closure, no fallback when groups are
infeasible, and target-independent splits tested. Group closure
matches a brute graph computation on 100 seeded small graphs.
Saved draft binds the option and is replayed before fitting.
For new review, the original explicit choice is honored only
with matching original CSV bytes; repeated new review records
require their own explicit choice. Cross-table exact vectors and
group overlaps still refuse scoring.

On the pinned UCI Concrete CSV, constructing the mixture proxy
from the seven ingredient values retains 1,030 records / 992
distinct full vectors / 427 groups and gives 621/206/203 records
at seed 17. All three partitions are disjoint in exact vectors
and mixture proxies. Fit budget 48: ExtraTrees selected, reserved
review MAE 7.95184 MPa, max error 35.17250 MPa. These are recorded
mixtures, not verified specimen IDs. This is a product development
replay, not independent field evidence, interval validation or SOTA.
35 numerical tests passed; 6 new tests re-run after error-message
adjustment. The ordinary Energy draft and all four exported files
at budget 48 were byte-identical to the earlier unbounded default.

## 03:30 checkpoint: installed-package repeat workflow

The expanded smoke explicitly checks the complete duplicate lifecycle
on a separately invented 82-record table with 80 distinct input
vectors and 10 original IDs linked into 8 components. It verifies
the mathematical bound (20 units maximum-error floor), refusal
without consent, all 82 record indices preserved in whole linked
partitions, a 24-record run and a new review of 3 recorded answers
at 2 distinct inputs. It checks that repeated new review needs its
own explicit choice, recounts the review MAE against the saved
model's predictions, and refuses shared exact input and sample IDs
even with the option. Original CSV and model bundle remain unchanged.
No real-domain accuracy claim.

Fresh wheel SHA-256
`86554d3aaca850e5eac3d689670b0d2a822a909e31b17656f0a422572c92dfd4`
built without dependency downloads, installed in a Linux Python
3.12.16 venv with existing system dependencies. Import verified
from the installed site-packages outside the checkout. Numeric-only
smoke passed in 33.315 s, full installed smoke passed in 152.157 s;
both execute CLI subprocesses with Python socket operations denied
(a regression guard, not a sandbox). It is a same-machine Linux
test, not cross-platform compatibility.

Complete source regression at parent `6f8ab36` (product sources
unchanged by this smoke/docs checkpoint): 196 product tests in
559.479 s, 150 agentic benchmark-tool tests in 23.761 s,
60 active-learning tests in 7.392 s, 3 local-workflow tests in
0.019 s; **409 tests passed**. Used one BLAS/OpenMP/MKL thread
per process and repository root on PYTHONPATH, with installed
smoke running alongside part of the source suite. These are
correctness and reproducibility checks, not comparative Agent
capability, user research, or an SOTA claim.

## 04:15 checkpoint: opt-in location of repeated observations

The local repeat audit now has `--locate`: assign anonymous
repeat-group numbers in first-occurrence order and return each
member's data-record and physical line numbers. Mark groups
with different recorded answers and all groups attaining the
largest nonzero exact observed error lower bound (even when
display rounding hides a positive bound). This is a location
aid for the owner's discussion, not error attribution. The
same source snapshot supplies the counts, positions and SHA.
No raw inputs or answers, no automatic edit/split/retraining.
Output is linear in the number of records, not all matching
pairs; at the 20,000-record cap a single repeated group returns
20,000 positions, not 199,990,000 pairs.

On the pinned real Concrete CSV, all 19 repeated vectors/57
records located, nine groups with different answers; group 4
attains the largest observed bound with records 107, 110, 112,
115 (physical starts 108, 111, 113, 116). Counts independently
rechecked against the source vectors. Default audit with the
earlier illustrative error limits is byte-identical to 02:30.
40 numerical tests passed, including five new cases: BOM, CRLF/
CR-only and multiline records, signed zero, tied and subnormal
bounds, no repeats and maximum record count.

Fresh Linux wheel SHA-256
`63dffc2d7b04a4a404c4505731273ee8f42e2ebbd7324162bc1abe4c730ad949`
installed offline in a venv. Initial pip invocation with checkout
PYTHONPATH erroneously treated the package as installed; isolated
import caught this, then cleared PYTHONPATH and reinstalled from
outside the checkout. Verified actual import from venv site-packages.
Numeric-only installed smoke 20.679 s passed, including exact
repeat-location expected records with Python socket events denied.
Latest complete source regression precedes this change (03:30);
no new independent benchmark, cross-platform or SOTA claim.

## 04:45 checkpoint: read-only forecast preparation

New separate command `check-forecast-data`: owner-named time and
numeric target columns, explicit UTC or local minute labels,
fixed step, validation/review start boundaries and optional
exact positive lag counts. Uses finite recorded answers only for
validation, not for planning. Unsorted inputs ordered by timestamp,
duplicate labels and off-grid inputs refused; gap and lag presence
counts computed from the observed label index without dense grid
allocation. Each of the three partitions reports total and eligible
records/missing-lag counts. The audit does not certify that past
answers would arrive on time, resolve timezones/DST, interpolate
missing times, or train. The ordinary numerical training command
rejects this audit. It is not a forecast model.

Pinned UCI Bike Sharing hourly source converted explicitly to two
fields (local minute label and recorded cnt). Derived CSV SHA
`9c58a87530105f6c0f9185c57c7ee90cefce8a621a93f83d7dcb00d2af5978b0`.
Hourly 1/24/168 lag audit, 17,379 records, 165 unrecorded slots,
75 gaps, 482 records missing at least one lag; 16,897 eligible,
matching the earlier separate forecast study. At May/July 2012
boundaries, eligible 11,127/1,464/4,306; audit only, no forecast
accuracy evaluated.

Seven forecast-check tests, six light CLI tests and forty numerical
tests passed. Tests cover sparse millennia (over five billion grid
slots without allocation), rank-independent timestamps, exact-lag
gaps, invalid dates/time basis, off-grid/duplicate records,
none/all-missing lags, science imports and socket operations blocked,
and refusal to train a forecast-audit JSON as a numeric draft.
Fresh wheel SHA
`c42ba57aa946ea42c51c8cb4f67355ac313f2d3954fcb224d094647bd2404d68`
installed offline in Linux venv. Source/installed actual dataset
audit reports byte-identical (SHA
`5dc6b23d9b0598103157ddf96303e59df396428557764ed79ab114f2607e9165`),
outside checkout and blocking scientific imports and Python sockets.
No cross-platform, independent benchmark or SOTA claim.

## 05:00 checkpoint: rolling-time model creation and reload

New separate run-forecast and predict-forecast commands use a
reviewed forecast audit, explicit use of all eligible training
history, chronological model selection and rolling review. Same
single read snapshot for validation and fitting. Four calendar
inputs and explicitly selected historical target lags only.
No future targets as training inputs. Saved model and manifest
checked before deserialization; new prediction time after audit,
exact past inputs on grid, no same-time/future history, no recursive
forecast or retraining. Existing point-regression workflow unchanged.

On previously audited real Bike Sharing CSV, 11,127 fit, 1,464
validation, 4,306 review records, ExtraTrees selected (validation
MAE 38.2261); review MAE 42.9593, RMSE 71.1477, maximum error
453.0625, median reference MAE 189.5569, 168-hour reference
62.6075. Independent review recount agrees. Earlier audit output
byte-identical. New timestamp 2013-01-01 00:00, history from source:
prediction 30.25; no ground truth for that timestamp. No operational
forecast or SOTA claim.

12 forecast tests (7 existing audit + 5 new run tests): drift
before fit, invalid empty partition, calendar-only, explicit consent,
held-out answer changes preserve model bytes and recipe, actual
past-only prediction, missing/late/off-grid/model/version refusal,
no overwrite/untrusted load. New wheel SHA
`83d5b1c8963a7a84b2020969729a254d543b54c8c6e038fcfecd5bd35741835f`,
installed offline in Linux venv. With Python socket events denied,
all four saved artifacts matched the source run byte-for-byte;
portable model and manifest produce the same forecast from supplied
history. This is same-machine verification, not cross-platform
compatibility or real user validation.

## 06:00 checkpoint: later-record forecast check, no retraining

New `check-forecast-model` verifies the saved audit fingerprint,
replays the original full source audit and checks time roles; old
portably usable forecasts remain supported by predict-forecast,
but new review rejects old unaudited manifests. Every supplied
new timestamp must be later and on grid. Exact earlier observed
labels only, no skipping records with missing lags; if any
are missing, no score. Model integrity and versions checked
before loading. All supplied new records scored with fixed model;
missing time slots counted separately. No training, selection or
updates. No security/provenance guarantee from fingerprints.

Pinned UCI Appliances source split before Apr 1, 2016, and Apr 1
through May 14. Derived original CSV SHA
`ca4a8f7402d03ab5c8c7340e6979a5a2b70ac51a43c65bbd3035e379c67a98d9`,
later SHA
`0330623273f10a22d9524863bf3928bd959909d77860db96105a84862509888d`.
Actual 6090/2016/2448 fit/validation/initial review, Ridge selected;
6,336 later scored, Zero missing slots and required lags. MAE
30.185608 Wh, RMSE 64.060495 Wh. Prior step MAE 26.818182 Wh
(RMSE 68.679831), a stronger MAE baseline. Both scores independently
recounted using datetime keys. Result SHA
`c95f8926fefba258773d73d1a52e0119b6d688983be51a97caad9b7f72187897`.
Previously studied data, not independent SOTA evidence.

All 15 forecast tests passed, including three later-review tests
for full score recount with unsorted rows, time overlap/too few
answers/off-grid/missing lags/original drift/mismatched report
and older manifest guards before loading, no model modification,
trusted opt-in and calendar-only missing slots. The previous
real bike model, split and report are byte-identical after
export; only the new audit fingerprint changes the manifest.

## 06:30 checkpoint: full regression and installed forecast workflow

At source head `78696ae2e0e51543b6239c042b0f320f0746419e`
all 446 source/benchmark tests passed in the Linux Python 3.12
environment with BLAS/OpenMP thread caps of one: 216 product
(531.167 s), 150 agentic benchmark (17.760 s), 77 active-learning
(7.232 s), 3 local-workflow (0.034 s). Wall times are observed
for this run, not performance comparisons. Tests and smoke ran
with some overlapping CPU activity.

Built fresh wheel SHA-256
`deba0914755b1d9858e58d0fe9bd5d68f9ff72aa663b90931e5fed677b48b121`
and force-installed without network dependencies into a separate
Linux venv. Verified import path is the wheel's installed package,
not the checkout. Expanded the existing installed smoke script
to include the rolling forecast workflow, with an independent
fixture containing 71 observed time labels, one absent label,
47 eligible records (23/12/12), fixed fit and review, portable
single prediction and eight subsequent observed targets. Independently
recounted errors and refused missing history, overlapping review and
altered source bytes. Bundle files unchanged. The smoke itself
initially failed because an appended blank line was an invalid
CSV rather than a valid changed snapshot; changed the fixture to
a valid changed numerical record, then reran successfully.

Forecast-only smoke passed in 15.945 s, whole installed smoke in
178.153 s. Both invoke the installed CLI outside the checkout
with Python socket events blocked, not an OS sandbox. An additional
installed real appliance review reproduced the earlier actual
6,336-record report byte-for-byte
(SHA `c95f8926fefba258773d73d1a52e0119b6d688983be51a97caad9b7f72187897`).
No model code changed in this checkpoint; new smoke and docs only.
No cross-platform validation, human usability test, or SOTA result.

## 07:15 checkpoint: explicit text trial draft

The new draft-text command verifies the original audit and CSV
bytes, requires explicit same-table review count or reserved
source, and sets a balanced validation partition. Cross-source
normalized groups can be excluded entirely only with explicit
permission; same-source repeats retained once only with separate
explicit permission. Normalized conflicting answers or missing
answers halt; no silent dropping/guessing and CSV unchanged.
No raw text or category names in the draft; source-index
partition/exclusion fingerprints bind exact choices. No fitting.

On actual UCI Sentiment Labelled Sentences CSV with IMDb
reserved, 3,000 records, normalize policy, 80 validation/category.
Two crossing-source and 20 within-source repeated records excluded
with both explicit flags; 2,978 retained. 1,822/160/996 roles.
Independent CSV accounting verifies all 3,000 records assigned
once, zero overlapping normalized keys and source-disjoint review.
Partition SHA `697e1cfced11195d38c64b2bf0bd4dfd845b9cdea4f73e7e819fcb41ffa3a569`,
excluded SHA `23e22bf69ba0016e850cb31d273997605e9a1663623213ef646dd83b4e1079ce`.
Repeated draft SHA
`d2c5db7c0745306a142094af1248da494f8841c4e2cabec7a87988c5bf309e62`.
Previous audit byte-identical. Eleven text tests (five new)
and six light CLI tests passed. No trained model or SOTA.

### 07:30 Taipei — real text model export and reload

* New `run-text` / `predict-text` local path uses an exact reviewed
  draft, explicit per-category training count, training-only vocabulary,
  validation-only selection and untouched review for the selected model.
  No automatic retry, external model API or hidden label acquisition.
* UCI Sentiment Labelled Sentences (CC BY 4.0, source fingerprint in
  text-preparation.md): 480 train / 160 validation / 996 IMDb-only review.
  Word logistic 119/160 validation, 641/996 review (64.3574% BA);
  constant reference 498/996. Review errors 355, not a quality target
  reached. Independent prediction/recount confirmed 301 and 340 correct
  out of 498 for each answer category.
* Two exact replays, one with Python socket audit hooks rejecting
  socket operations, matched model/manifest/report/split bytes.
  Model SHA e5095dd533c14a4c441533d939b1faf412df8bc423e946951f5ba51ce52bf225,
  report SHA 5d0fe1bcd4070366ee767369d1232814fd6995b039bcfd4091c13d3ad608f5d2.
  Tests: 17 text and 6 lightweight CLI checks, including candidate failures,
  tamper and input refusal before deserialization, and two-file handoff.
  Local bounded text classification only; no claim of general language
  model training, human usability validation, or SOTA.

### 07:45 Taipei — design for text source transfer

Static Chinese mobile discussion card: actual 480 fit, 119/160
validation (Amazon/Yelp) and 641/996 held-out-source review (IMDb).
Both bars use the same scale; 355 errors visible. Different source
and role, not causal evidence or future guarantee. The owner's intended
source is an open question; each choice calls for fresh previously unused
examples, and the coordinator preserves the current model without
starting new training. Rendered/inspected at 360px logical width;
29 text bounds no intersections, four targets at least 46px high,
minimum checked contrast 5.09:1. Visual draft only, no interactive
implementation or human-use result.

### 08:00 Taipei — frozen text-model check on separate labelled texts

* `check-text-model` compares original complete snapshot fingerprint and
  normalized keys of all original rows against all new texts. Rejects
  overlap, repeats, blank/unknown answer, missing category and size
  violation before loading; existing bundles without fingerprint still
  predict. No refit, output files or bundle changes. Does not establish
  independence beyond exact normalized text or detect prior separate
  review reuse.
* Real retrospective Amazon-only trial from UCI corpus: 1,000 source
  rows, explicit same-table 80 validation + 80 review per category,
  240 fit per category. Within-source 114/160, 71.25% BA. Yelp:
  eight rows of repeat groups explicitly excluded in preparing the
  test table, no overlap with Amazon, 992 scored. 700 correct,
  70.6348% BA; 435/494 and 265/498, pronounced asymmetry. Constant
  reference 50% BA. Separate prediction/recount and CLI JSON matched
  review; four files unchanged. Original hash
  ae1b1534f72529cde76801196bcd8d190b2b5b8c1c5c0683d8cd5065182513a5,
  Yelp hash 3d6c8ba54835cd563c8e13d747b39df09758347952b7f830039a03b345730789,
  report hash 37fa96fdcd0eda4f93302752cdceaab59fe7480cb27e29c0ec1109c84df8035d.
* Earlier 07:30 full three-source model/report/split bytes identical
  after new manifest extension. 20 text and 6 light CLI tests passed.
  No SOTA or live deployment claim.

### 08:15 Taipei — larger text recipe menu did not win

On the reused UCI sentiment matched development splits, added joint
word/character TF-IDF logistic and binary word log-count ratio
LinearSVC (simplified NBSVM inspired by Wang and Manning, ACL 2012).
All 48 prior baseline selections, scores and counts reproduced exactly;
same 120/480 training labels and 160 validation labels per arm.
Expanded selection (5 vs 3 fits) changed BA at 120 labels:
same source 69.00→68.67%, other sources 66.38→65.88%;
480: same 77.50→77.46%, other 69.92→69.83%.
At 480 same-source mean compressed selected model size decreased
155,009→117,367 bytes but review 1 win/8 ties/3 losses, not a
Pareto improvement; no default change. Two 240-fit replays 31.148 /
33.989s, identical ledger SHA 9ab0fe33d477661776771187c6196f263b5e46f5524d609c27a59979a76a9ea0;
83 active-learning tests passed. Unequal compute, repeated development
review data, no broad or confirmatory SOTA claim.

### 08:30 Taipei — bounded local image preparation, no fitting

New optional Pillow image audit with explicit CSV column roles and
folder. Descriptor-relative regular-file access rejects relative
symlink/traversal/FIFO and unsupported/oversized/rotated/transparent/
truncated images. Only bounded static PNG/JPEG decoded, exact
dimension+RGB keys and file-byte duplicate/source counts, no
training, path output or image modifications. POSIX-only safe access,
no perceptual duplicate/source independence claim.

Actual Fashion-MNIST official training files (Zalando Research, MIT;
see image-preparation.md): first200 per category/2,000 total, all
28×28 grayscale, distinct2,000, each decoded PNG exactly matches
source bytes. 1,033,690 file bytes, 1,568,000 pixels. Audits 0.468 /
0.450s same JSON, SHA 82b8adea0822a00b750c996ae508dc42b302a28dd247050e0ae9e32a80e9e9d6.
Installed wheel SHA 244fad4f4ae33176dff3b238caa5016ae0dca3899d09212ebc03316e6d4efd48
outside source with socket/training-import audit denial same result.
5 image and 6 light-CLI tests passed. Official test files not decoded.
Image model fitting and prediction not implemented yet; non-SOTA.

### 08:45 Taipei — reviewed fixed-grid image draft

`draft-image` replays original CSV/image-byte fingerprint and audit.
Explicit small original gray/RGB view, no silent crop/resize/color
conversion. Rejects differing dimensions, >4096 pixels, embedded
profiles, conflicting pixel group answers and unconfirmed repeats.
Opt-in whole crossing-group exclusion, first consistent repeat kept,
no original file changes. Actual 2,000 Fashion-MNIST development
images: 1,300 training pool / 300 validation / 400 review, 10 balanced
categories, independent original IDX recount and no raster overlap.
Partition SHA 38be55ff637bac6384542319c350a643cf4e9029b920fc1947c91f6a168350db.
Shared deterministic labelled partition routine (text replay
byte-identical), 9 image + 20 text + 6 light CLI tests. No fitting
or official test data used.

### 09:00 Taipei — real fixed-grid image training and export

`run-image` replays exact reviewed draft, uses pixel buffers from
the exact checked snapshot, explicit per-category count, fixed
pixel logistic/ExtraTrees64/RBF-SVC menu. No transfer model, GPU,
external API or review-driven refit. With Fashion-MNIST training
subset 800 fit/300 validation/400 review, validation 80/80.67/83%;
RBF winner 329/400 (82.25%), constant 40/400. Per-category
33,35,29,34,31,36,18,36,38,39 of40 (one category only45%).
Independent raw IDX reload reproduced every count. Model603,000B
SHA 6ce6a808b9184328ccf33c5cc2a87406d982635deeade32793b1bd67cde65ec1;
four exported files identical on two processes 6.209/5.693s
(second socket audit denied), prior draft bytes unchanged. 12
image+20 text+6 lightweight CLI tests. Portable direct prediction
CLI pending. RBF artifacts can retain training pixels; not committed.
No independent source/official test/SOTA claim.

### 09:15 Taipei — standalone trusted image prediction

`predict-image` needs only model+manifest, new CSV image column
and explicitly selected folder. Same bounded reader, strict saved
shape/color view, model hash and exact dependencies before loading.
No implicit resize, original training table requirement or refit.
Real 200 same-source Fashion-MNIST training examples outside prior
2,000, exact raw arrays disjoint; 200 predictions equal independent
raw IDX reloaded prediction, 162/200 correct (81%; category counts
16,20,12,15,13,20,10,17,20,19 of20). This is development data,
not independent deployment or official test. Source and installed
wheel SHA 1a5c8445481b0b382bc03279d20903170aaea02a4717a528c5e8c643d24e8fd2
(outside checkout, socket operations denied) prediction JSON byte
identical SHA d6f1fe223ebe6c19caf8d2a83e66c167504479d60be388279ea9e379df35b06c.
Two bundle files and previous audit/draft unchanged. 14 image + 6
light CLI tests passed, including bad shape/mode/path, tamper and
version refusal before deserialization. Non-SOTA.

### 09:30 Taipei — frozen image-model review with full snapshot check

`check-image-model` binds original complete CSV and ordered file
bytes. Exact dimension+decoded RGB overlap against every original
row (including unused/excluded), within-review repeats, unknown/blank
answers and inadequate category support refuse before trusted model
loading; no silent row removal/refit. Same frozen model and already
inspected 09:15 200-image batch replay, 162/200 (81%), 10% constant,
all ten category counts match independent predictions, both model
files unchanged. 3.059s source check; second Python-socket-denied
replay same JSON SHA b29c3de6aeb96087ce0c586322089e65d93db122095864ec6a134f4002335974.
16 image and6 light CLI tests passed; metadata re-encoding original
unused image detected as same pixels, changed original bytes refused.
Not new independence evidence; no prior-review history or perceptual
duplicate proof, no SOTA.

### 09:45 Taipei — photo observation discussion design

Original vector whole-shirt/detail comparison, explicitly schematic
not training input or prediction. Real small image trial evidence
329/400, weakest18/40, 28×28 grayscale; no claim detail caused
errors or result transfers to larger color photos. User chooses
whole/object versus detail or own idea/pause; coordinator preserves
originals, no automatic crop/resize/training. Rendered720×1950,
visual inspection 360px logical; 26 text bounds no intersections,
four targets≥46px, conservative contrast≥5.99:1. Static only.

### 10:00 Taipei — classical image features with measured tradeoffs

Fixed raw RBF vs simplified 324D HOG vs normalized raw+HOG1108D,
same Fashion-MNIST 2,000 training-subset data, 5 fixed new seeds,
nested200/800 fit,300 val/400 review per split, one fit per
fixed method. Raw/HOG/joint BA200:75.60/77.20/79.80%; BA800:
82.15/81.60/83.95%. Joint vs raw 5/0/0 and4/1/0, every validation
selection joint, but mean model bytes182,076→448,849 and
591,672→1,427,496; review latency roughly2.2–2.8× or1.6–1.8×.
HOG-only 324 rather than784 dimensions, 800 review faster but
accuracy falls and compressed bytes grow. Category6 at800:
98→116/200 repeated review visits. Two30-fit replays 11.955/11.703s
ledger SHA 11bb97ad4726f122d31813ef4ab18b204a1612dafde4ee11ed3695c8cc4e4352.
No equal compute, no independent dataset or official test,
no default switch. See FASHION-HOG-DEV.md for measured prep/fit/
predict times and storage. Three targeted tests and all 86 active-learning tests passed.

### 10:15 Taipei — second RGB corpus, fixed gradient tradeoff

Official CIFAR-10 binary archive checksummed; read only first training
batch, 200/class for2,000 distinct RGB32×32. Same5 split seeds,
200/800 fit,300 val/400 review. Fixed raw RGB vs luminance HOG vs
normalized joint, one C4 RBF fit per recipe. At200 BA28.45/36.45/39.85%;
at800 37.05/44.55/49.50%. HOG-only wins5/5 both, model ~4.26×/4.16×
smaller; 400-image feature+predict median ~3.0–3.1× and11.6–16.5×
faster respectively on two local runs. Luminance omits color and
previous Fashion-MNIST HOG800 loses accuracy, so no universal/default
claim. Fusion gains more accuracy but larger model. Validation menu
39.20% at200,49.50% at800, needs3 fits. 2×30 fits 62.847/55.853s
identical ledger SHA f1036d3a6e391fa522e07af7d306d48f0ea630086bed46db3375989cea71147f;
prior Fashion-MNIST ledger unchanged, all89 active tests. No official
test or independent deployment/SOTA, no raw data/weights committed.

### 12:30 Taipei — full multimodal regression and an actual offline kit

At parent `cca44904b2f4d1cb8d22e412d6db0f9d780c4fa9`, all source
package and benchmark tests passed: 260 product (546.188s), 150
agentic (12.840s), 94 active-learning (5.464s), 6 local-workflow
(0.023s), total **510**. Single-thread BLAS settings, Linux CPython
3.12.16. This is the full regression after text and image extensions;
not a model-ranking or human usability test.

The working image workflow now supports explicit square fit and
optional compact color/texture features; see [image preparation](../image-preparation.md).
The [positive color histogram result on agricultural photos](beans-color-texture-development-2026-12-24.md)
and [negative transfers on two image tasks](color-texture-transfer-development-2026-12-24.md)
are kept separately, no automatic feature change. Local text, single-target
numerical and one-step forecast modes have their own preparation and
review guides in README. Updated the onboarding skill to route by the
person's idea (validated front matter and local links), rather than
treat every project as tabular classification.

Built the development wheel with the updated package description
(91,592 bytes, SHA-256
`89069767c80e2790985ae8da3257293a40ba53563a9beb698f112172d06df5a8`),
downloaded the six compatible pinned dependency wheels, and installed the
seven wheels (68,110,981 bytes) into a new venv with no system-site packages,
indexes, cache or Python sockets. Separate one-byte-tampered Pillow wheel
was refused by hash in dry run. The installed package's existing Beans
color review (49/60), text review (700/992), appliance forecast review
JSON, and four re-fitted Beans exports matched source results exactly.
The invented full base/table, numerical and forecast smoke, and newly
added text and image smoke alternatives, also passed with socket denial.
Each modal smoke checks a later batch without refitting and refuses
overlap before loading. [Wheel hashes and smoke record](offline-wheel-transfer-development-2026-12-24.json).
[Offline instructions](../offline-wheel-transfer.md) include optional image
support. Files are not redistributed, no external upload or cross-platform
claim. Main remains v0.4; SOTA and the complete interactive VibeML
workspace have not been established.
