# TrialPlot verification checkpoint · 23 Dec 2026

**The local workflow passes regression checks. No comparative SOTA claim is supported.**

## What ran

On Linux x86-64, CPython 3.12.16 and scikit-learn 1.8.0, with numerical
libraries limited to one thread:

| Check | Result | Tested revision |
| --- | ---: | --- |
| Product tests | 101 passed, 310.172 s | `156a18443a486f266aac6648bb55a10c237618b8` |
| Agent benchmark tools | 144 passed | `d350c07011a62af8938e74c09b3f864fb1dc7629` |
| Active-learning benchmark tools | 13 passed | same |
| Local workflow probe tests | 3 passed | same |

Between these two revisions no product code changed. The later revision
adds the installed categorical smoke and its documentation. That smoke
passed in each of two Linux environments, scikit-learn 1.5.2 and 1.8.0:
each trained and reloaded its own model. It did not test cross-version
loading or user-facing browser interactions.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=.
python -m unittest discover -s tests -q
for suite in agentic active-learning local-workflow; do
  python -m unittest discover -s "benchmarks/$suite" -q
done
```

## 04:15 Taipei regression rerun

On revision `29d217169b6f0cb666b572890694023756070324`, **104 product
tests passed in 276.161 s**. The benchmark tool suites passed **144,
13 and 3** tests respectively using the commands above. Environment:
Linux x86-64, CPython 3.12.16, scikit-learn 1.8.0, NumPy 2.3.5
and joblib 1.5.3; numerical libraries limited to one thread.

The product run includes the draft column-role check: changing how a
column is read is rejected even when the file and split stay unchanged.
A separate fresh wheel, built from that revision with existing
dependencies, passed `scripts/smoke_installed.py` outside the source
tree. The smoke trained and reviewed the parcel and Chinese
categorical examples with Python socket calls blocked. This is a
Python-level check, not OS isolation. The new installed smoke used
only scikit-learn 1.8.0; the earlier checks above used two environments.
These reruns do not add benchmark scores or usability evidence.

## What those checks do not prove

- **Local workflow:** The same toy parcel model scored 7/7 on the tutorial
  holdback and 4/8 on a deliberately hard boundary table. These scores
  should not be pooled or read as future accuracy. The
  [desktop draft](../design/parcel-research-table-desktop-zh.svg) shows
  the difference without claiming a new run is needed.
- **Added value from an agent:** On three explored Car Evaluation folds,
  both the scaffold and the simple highest-validation-score rule picked
  the same artifact bytes. Mean balanced accuracy was 90.47% for each;
  the scaffold used nine planner calls and the fixed rule used none.
  That is evidence for keeping the fixed selection rule here, not for
  general agent superiority. [Methods and failure cases](../../benchmarks/agentic/CAR-SEARCH-DEV.md).
- **Label budget:** On one writer-separated development cohort, a
  writer-balanced second batch averaged +0.71 points vs uniform with
  the same 40 labels, but lost on two of five folds. No default changed
  and the official test was not opened.
  [Paired records](../../benchmarks/agentic/PENDIGITS-HOLDOUT.md#balancing-writers-as-well-as-labels).

Before a comparative claim, complete an independent suite with the
[frozen benchmark gate](../../benchmarks/agentic/BENCHMARK.md): same-model
bare control, strong fixed baseline, sealed evaluator and all failed runs
retained. The [original inventory](../../benchmarks/agentic/openml-candidates/README.md)
admitted none of its eight candidates; it is not the required suite.
Before a usability claim, test with intended users. No deployed
interactive workspace or human usability result is covered here.

## 05:30 Taipei transfer check

The optional third argument to
[`scripts/smoke_bundle_transfer.py`](../../scripts/smoke_bundle_transfer.py)
checks the same unchanged copy in an environment with different
dependencies. Use three distinct Python launchers with TrialPlot
already installed:

```sh
python scripts/smoke_bundle_transfer.py /path/to/maker/python /path/to/reader/python \
  --different-reader-python /path/to/different/python
```

Two offline runs on one Linux host gave identical output. With
scikit-learn 1.8.0 at both ends, the two-file copy returned the same
`standard`, `oversize` predictions after removal of the original
export. With scikit-learn 1.5.2, the unchanged bytes passed the
fingerprint check, but the checker reported both versions and exited
before parsing a deliberately absent prediction table. No prediction
or model loading was attempted in that environment. A deliberately
changed copy also failed the fingerprint check. This tests handoff
behavior, not how a model performs under different dependency versions.

## 07:15 Taipei regression and installed-example rerun

All four suites ran on `1bfcb003ba21bee653ee08285f1f00f4fadbb561`
(Linux x86-64, CPython 3.12.16, scikit-learn 1.8.0, NumPy 2.3.5,
SciPy 1.17.0, joblib 1.5.3):

| Check | Passed |
| --- | ---: |
| Product | 107 |
| Agent benchmark tools | 149 |
| Active-learning benchmark tools | 13 |
| Local workflow probe tests | 3 |

The product suite completed in 239.065 s after restarting an incomplete
run following a connection interruption. This is not a speed benchmark.
The agent suite includes the optional pre-run family roster guard; the
product suite includes withholding input checks for a legacy bundle
whose model fingerprint was never recorded.

A newly built wheel from this commit was installed without network
dependency resolution in a fresh virtual environment using the same
host dependencies. From outside the checkout directory, the socket-blocked
smoke passed the parcel draft, model export, two-example review, and
Chinese input with a previously unseen category. This does not test
cross-platform use, human workflows, or comparative model quality.

## 10:15 Taipei validation-limit rerun

On `bed9397685f789023448f91352a75b35cf21a6fa` with the SIGINT test
fixture adjustment in this checkpoint, 111 product tests passed
(306.431 s). The three benchmark-tool suites passed 149, 13 and
3 tests on the unmodified revision. Same Linux and dependency
versions as the 07:15 run.

The first run's only product failure came from launching its suite
as a background shell job: the test subprocess inherited SIGINT
ignore. The original test passed in the foreground. The updated
test installs Python's normal interrupt handler in its own test
subprocess and passes under a background launch too. Product code
and interrupt handling did not change.

A fresh wheel built from the tested product revision ran outside
the checkout with Python sockets blocked. The fictional parcel
draft preserved a zero-slot limit; its run flagged zero of seven
validation examples and missed all four positives. Requiring no
misses or false alarms and at most three total flags stopped
without a final score or model bundle. These tests do not measure
future workload or comparative performance.

## 10:30 Taipei installed checks made repeatable

The standard `scripts/smoke_installed.py` now repeats both validation
workload cases. It checks that the infeasible run leaves no final or
staged directory, and checks every file in the previous successful
export byte for byte. The script itself did not change the installed
package. The full smoke and its header-only mode both ran outside the
checkout using the same offline wheel as the preceding section; the
package source files match those at `cf9a7ee9b4cb03bf5227d330c8163fc7d7450e74`.

## 15:30 Taipei regression and installed first-answer planner

On revision `247788f184990aa21337eb6173c57e553693938c`, all four suites
passed using the same Linux, Python and library versions as above:

| Check | Passed |
| --- | ---: |
| Product | 117 (270.044 s) |
| Agent benchmark tools | 150 |
| Active-learning benchmark tools | 28 |
| Local workflow probe tests | 3 |

The full suite includes the explicit experimental `plan-labels`
command for entirely unanswered numeric candidate tables, alongside
existing labeled training, export, review and draft checks. It refuses
mixed answers, repeated predictor records, unsafe numeric inputs and
impossible budgets. The product test checks original file bytes and
logical/physical record locations; the research-tool test matches
the representative selections with the existing development rule.

A fresh wheel of the tested package (SHA-256
`3d64ff47979c0fa080c3484f7d932510fd639422de2ada861674e55183240bef`)
installed without network dependency resolution in a separate Linux
virtual environment using existing system-site libraries. From outside
the checkout, `scripts/smoke_installed.py` now exercises both first-answer
selection methods on 12 invented records: four distinct suggestions,
same result on repeat, source fingerprint and line numbers checked.
No file is created or modified by the planner. After a manual answer
is added, the command refuses to process the mixed table and leaves
the file unchanged. The existing full training/handoff checks and
separate header-only smoke passed too. Python socket events were denied
in subprocesses; this is not OS-level isolation, independent dependency
versions or platform compatibility.

The installed workflow is still not an automatic partial-annotation
import/resume or interactive interface. No comparative SOTA or human
usability result follows from the regression pass.

## 16:30 Taipei installed partial-answer check

Fresh wheel built from `830263613cd6155f1a41a5c5609a4c7e9fff4de2`
(SHA-256 `fe00e5d1b64bdfd3bc984ecc8be2c8e73eff0ce0973c5fa25e7987e7c7ce0126`),
installed without resolving dependencies over the network in a new
Linux system-site virtual environment. The extended full installed
smoke and header-only smoke ran outside the checkout with Python
socket events denied.

The new smoke generates a local four-record proposal, edits exactly two
fictional answers in a separate copy, checks both file hashes, exact
completed/remaining record numbers, absence of the invented answer
text in the JSON result, no training, repeatability, and unchanged
files. An edited measurement and an answer outside the suggestion are
rejected. A changed source and a mismatched plan both fail even when
the answered copy is absent, before trying to open it. Rejections
do not modify the checked inputs or create training output. Existing
training, export, offline prediction and validation-limit smoke checks
also passed. Only the smoke script and this verification note changed
in this checkpoint; no new answer-import capability or SOTA result.

## 18:15 Taipei regression and installed subset/review workflow

At product revision `3be9159ace86bcc16f06e3c9bd3fc697cf5863c2`,
the full four suites passed in Linux, using Python 3.12.16 and the
same sklearn 1.8.0, NumPy 2.3.5, SciPy 1.17.0 and joblib 1.5.3
as the preceding local checks:

| Check | Passed |
| --- | ---: |
| Product | 134 (505.080 s) |
| Agent benchmark tools | 150 |
| Active-learning benchmark tools | 35 |
| Local workflow probe | 3 |

The installed smoke now verifies explicit export of only two checked
answers, byte fingerprints, exact CSV record text, no stdout answer
text and no overwriting; it checks the planned review against the
entire original pool, including a deliberately reused, unselected
unanswered record. The nonmatching case returns zero overlap and
the matching case returns one of two review records and exit status
2 without altering input or output files. Both full and header-only
smoke checks passed, including existing training and model handoff.
The two new checks do not train or assess a model; they do not prove
sample independence.

Fresh wheel SHA-256:
`5839cdff5db72e27b20fadb7e9063527d5088c522e70166120579ed4d2542f15`.
The first install command executed in the source directory with
PYTHONPATH set, allowing pip to mistake local package metadata for
an installation. Its isolated smoke correctly failed to import the
package. Reinstalling the exact wheel outside the checkout with
PYTHONPATH unset and --force-reinstall resolved this setup issue;
the package import path was explicitly verified inside the new
virtual environment's site-packages. All smoke subprocess calls
denied Python socket events. This is not OS isolation, a
cross-platform verification, a usability study, or a SOTA result.

## 20:00 Taipei checkpoint: verify the review version and location

Product revision `82282a5b384c603a69c6311d73669f1384443b94`:
all four suites passed in Linux (Python 3.12.16, scikit-learn 1.8.0,
NumPy 2.3.5, SciPy 1.17.0, joblib 1.5.3). Single numerical-library
thread; the installed smoke ran concurrently with the source suite
for part of the run, so the elapsed times are not performance scores.

| Check | Passed |
| --- | ---: |
| Product | 139 (526.896 s) |
| Agent benchmark tools | 150 (14.123 s) |
| Active-learning benchmark tools | 35 (1.723 s) |
| Local workflow probe | 3 (0.160 s) |
| Total | 327 |

Fresh wheel SHA-256
`f5e3742ae758be6d75e433322aaf4569f405c7533ec41c15795371308f043ee5`.
Installed into a fresh virtual environment with system-site libraries
and dependency resolution disabled; confirmed the import came from
the virtual environment, not the checkout. Both full and header-only
installed smoke passed outside the source tree, with Python socket
events denied in every command.

The new installed smoke verifies exact anonymous locations for an
unselected candidate that also appears in the review table, without
changing the default overlap report or exposing answer text. After
training a different fictional parcel example, it checks the two
review records against the training table, passes the resulting review
fingerprint to both local scoring and paired comparison, and verifies
that their counts are unchanged from ordinary scoring. Appending one
blank line to the review copy then causes both scoring commands to
refuse that outdated fingerprint without emitting a score. The
review copy and all four exported bundle files remain unchanged by
the failed commands. This checks file-version consistency only;
independent samples, correct answers, a trusted model, and general
accuracy remain separate concerns. No interactive UI, independent
dependency/platform comparison or SOTA claim follows from the pass.

## 21:30 Taipei checkpoint: continue a checked batch without losing answers

Product revision `f0456de19441d43fd7b3b013ed67109ecf4fd760`.
Fresh Linux virtual environment (system-site dependencies, installation
without resolving dependencies); Python 3.12.16, NumPy 2.3.5,
SciPy 1.17.0, scikit-learn 1.8.0, joblib 1.5.3.
Wheel SHA-256:
`340ff4d19204f7b9003b47354fa858926f8a83016b5f25dabbdf6f5d14f05d01`.
Verified the import came from installed site-packages outside the checkout.
Full installed smoke and header-only smoke passed with Python socket
events denied. Nine targeted source tests for continuation and marginal
coverage also passed (8.424 s); no new full-suite run.

The new smoke creates a four-record representative proposal from the
fictional 12-record pool, fills and verifies records 6 and 11, and
explicitly resumes from that **full checked copy**, not the smaller
exported subset. The two-record marginal-coverage proposal selects
3 and 8; only record 3 is answered. Both removing whitespace from a
previous answer and adding an off-plan answer cause export to fail without
writing output. A valid export contains exactly records 3, 6 and 11 in
source order with the old answer text preserved, including whitespace.
The result reports one newly answered and one outstanding record;
two previous answers remain retained. A third proposal on the full
checked copy sees three completed, nine unanswered and requests two
distinct unanswered records. Earlier plans/copies and the verified
subset remain byte-for-byte unchanged; a repeated export refuses
overwrite. JSON does not expose the invented answer values, and none
of these labeling operations starts training.

This is integration evidence for local CLI handoff, not a true annotation
study, model-accuracy gain, automatic session history, or a SOTA result.
The operator explicitly supplies the previous checked copy each time.
Only the smoke script and this verification note changed.

## 22:30 Taipei checkpoint: show the exact answer-category shortfall on request

The HTRU2 replay exposed a real usability gap: the existing readiness refusal
counts missing examples without naming the scarce answer. A new explicit
`check-csv --answer-summary` mode uses the same local CSV parsing, feature
identity and duplicate/conflicting-answer/group rules as training. It
returns answer names, distinct input counts and per-observed-category
shortfalls against the same minimum constant. It also reports whether
two categories are present and fingerprints the exact parsed CSV snapshot.
Absent answer categories cannot be inferred. No seed, split, training,
new request or file write is involved. Clearing the count requirement
alone is not proof of a feasible split; different numeric measurements
need not come from different physical sources.

Re-created both 60-record subsets from the
[HTRU2 replay](../../benchmarks/local-workflow/htru2-model-handoff.json)
using its recorded selected positions. Both files' SHA-256 values
exactly matched the replay's exported-subset fingerprints. The new
summary returned the following actual counts:

| Subset | Answer 0 (distinct) | Answer 1 (distinct) | Shortfall for 1 |
| --- | ---: | ---: | ---: |
| Uniform | 54 | 6 | 2 |
| Representative | 42 | 18 | 0 |

The ordinary (non-opted-in) preflight stdout and stderr stayed
byte-identical to the parent revision for both subsets, including
the uniform refusal and representative success. Sixteen targeted
tests (five new answer-summary, sample readiness, group summary,
and light CLI) passed in 26.016 s. Tests include signed-zero and
categorical identity, ignored and group columns, conflicting answers,
an absent second category, no split even with sufficient counts,
and the limit on category count. The explicit summary contains answer
names; default preflight and error messages do not. This is a
local inspection capability, not a model quality improvement or
implemented interactive consultation.

## 23:30 Taipei checkpoint: installed answer-count privacy and readiness

Product revision `629ede06b3ce657c53c1d64f12d58d97a92b7661`.
Fresh Linux virtual environment (system-site dependencies, installation
without dependency resolution); Python 3.12.16, NumPy 2.3.5,
SciPy 1.17.0, scikit-learn 1.8.0, joblib 1.5.3.
Wheel SHA-256:
`5bf35c17736cb6bdf4f6b13215a007edcb77f28860c05c40c93a5b063723df21`.
Import verified from the installed package outside the checkout.

Full installed smoke passed (132.968 s) and header-only smoke passed
(0.347 s), both with Python socket events denied. This is a local
regression check, not an operating-system network sandbox or an
independent cross-platform environment.
The new installed smoke constructs a fictional table with 27 records
including a signed-zero repeat, producing 26 distinct measured inputs.
The ordinary readiness refusal reports two missing examples without
showing the invented answer names. Only the explicitly requested answer
summary reports the two names (20 and 6 distinct examples, respectively),
the deficit, exact file fingerprint, and its sharing warning. Repeating
the summary produces the same result; the nonsensical seed argument is
rejected. The source and directory contents remain identical and no
training is triggered. The rest of the installed smoke also verifies
first and continued answer collection, checked exports, read-only
review separation, model handoff, categorical input, and constrained
binary decisions. No scientific accuracy or SOTA claim follows from
these tests.

The agentic benchmark tool suite (150 tests), active-learning suite
(49 tests), and local-workflow suite (3 tests) all passed.
The complete product source regression at the same revision passed
153 tests in 631.530 seconds; with the three benchmark-tool suites,
355 tests passed in total. These counts include automated checks, not
independent model-quality experiments. Only the smoke script and this
verification record changed at this checkpoint; the wheel's product code
is unchanged.

## 23:45 Taipei checkpoint: verify the preceding batch when continuing

An earlier continuation accepted any explicitly supplied partial table.
For users returning to an earlier TrialPlot request, the new optional
`plan-next-labels --original OLD --csv FULL_ANSWERED_COPY --plan OLD_PLAN
--budget N --method METHOD` checks the previous proposal and answered
copy first, inherits answer/measurement columns, and plans against
the same bounded snapshot that passed verification. The ordinary v2
plan format and manual continuation remain unchanged. This proves
consistency with the supplied previous plan and data, not answer
correctness, identity of all earlier sources, or a signed history.
The user must keep each prior source and plan. No training, writing,
or automatic labeling takes place.

Thirty label-related source tests (six new), plus four light CLI
tests, passed in 55.802 and 2.828 seconds respectively. New cases
cover matching manual continuation for all three methods, source or
plan drift before reading a missing copy, off-plan answers and changed
non-answer fields, preserved prior answer text across two batches,
zero completed answers, and a changed file after successful verification.
The last case proves the next proposal still uses the checked bytes;
a later verification against the changed file would reject its hash.

A fresh Linux virtual environment installed an offline wheel without
resolving dependencies. Wheel SHA-256:
`b696323655709c449f4194cce10da6a459688ac91899749004161d235bc66c56`.
The targeted installed continuation smoke (36.648 seconds, outside
the source tree with Python socket events denied) checked the actual
12-row fictional table, first answers 6 and 11, second suggestions 3
and 8, then one new answer 3. It refused an edited old answer and an
off-plan answer before proposing a next batch, preserved all earlier
bytes, and generated a third proposal without re-requesting any of
the three completed answers. The verified second proposal exactly
matched the standalone version 2 plan. Full regression was not
rerun after this code change; there is no new model-quality claim.
