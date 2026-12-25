---
name: trialplot-onboarding
description: Help a beginner set up TrialPlot, try its offline example, or agree on and verify a supported local model trial.
---

# First successful TrialPlot run

Talk about the person's idea and what a useful answer would look like.
Handle the commands yourself when their chosen computer is available.
Explain technical terms when asked, not as a prerequisite to trying.

- **Just trying it:** use the fictional parcel files in
  [the walkthrough](../../examples/parcel-routing/README.md) or the
  [fictional measurement project](../../examples/paper-drying/README.md)
  if a numerical question better matches their idea. Do not ask for
  personal data, an account, a GPU, or an API key.
- **Their project:** clarify what to decide, when that decision is
  needed, and which column holds the answer. Ask only the missing
  questions that change the trial. A field written after the answer
  is known is not available before prediction. If the person confirms
  one should be excluded, carry that choice into the draft with
  `--ignore-column`. If some rows are repeated readings of the same
  item, discuss the group column; don't assume each row is independent.
- **Not ready to run:** continue discussing their idea or try the
  example. Never train on a file simply because someone mentioned it.
  Local setup and data checks do not imply approval to upload data,
  enable a remote planner, pay for anything, or start training.

## Set up

Prefer the person's existing checkout or extracted release. Check the
installed environment with `python -m agentic_automl doctor --language zh` (or the person’s language). It checks actual local capabilities without training or installation; a missing optional image or discussion component does not prevent other trials. For older releases use `python -m agentic_automl.doctor`. TrialPlot
requires Python 3.10+. If there is no local copy and Git is available,
clone the public repository and choose the branch the person requested,
rather than silently switching their project to a development branch.

If needed, create a fresh venv in the checkout and install the package
into it (these installation steps may download software). On macOS/Linux:

```sh
python3 -m venv .venv
.venv/bin/python -m pip install .
```

On Windows PowerShell use `py -3 -m venv .venv` and
`.\.venv\Scripts\python.exe -m pip install .`.
If venv fails because Linux Python lacks `ensurepip` and uv is already
available, use the [verified uv fallback](../../docs/local-setup-with-uv.md).
If setup is still blocked, name the specific missing piece. Do not
install globally, modify system settings, or claim a container exists.

## Choose the workflow that fits the idea

Use the [read-only intent contract](../../docs/intent-discussion.md) if
helpful: it preserves the user's wording and proposed dimensions, asks
one missing question at a time, and keeps unsupported goals open for
research. It does not infer the intent or authorize fitting. Populate
only what the person actually said or what is clearly marked for their
review. Leave undecided fields open; do not nag them for a response.

Check the actual installed version/branch supports the command before using it.
On the development branch, choose the local workflow by the answer the person
wants, not by imposing a model architecture:

- Category from a small table: use the CSV workflow below.
- Number from measured inputs: [numerical prediction](../../docs/numerical-prediction.md).
  Confirm whether answers are complete, all blank, from an earlier
  measurement plan, or a mixed table without such a plan. Record the
  choice using `draft-intent --numeric-answers` instead of guessing from
  the file type. For all-blank answers, agree on affordable fitting,
  model-choice and review counts and acquisition method. Use the
  read-only `plan-numeric-measurements`; export a small worksheet only
  after actual plan approval. When returning with measured answers,
  keep the original candidate and plan; verify the full answered copy
  or explicitly import/merge compatible worksheets (no secret
  overwrite, conflicts require review). Partial answers stay saved but
  cannot start fitting. The confirmed plan and full answer fingerprints
  are both required for `run-numeric-measurements`. Do not re-request
  existing answers or resplit only the measured rows. A mixed table
  without a plan remains open for discussion; use the optional read-only
  `check-numeric-answer-coverage` to count known/blank records and linked
  groups. Its blank count is not a task list. If the person explicitly
  wants existing answers for fitting only, record `draft-intent
  --numeric-answers supplement`, review the changed intent and confirm
  it separately. `plan-numeric-supplement` can then propose new disjoint whole-group selection/review and fitting
  measurements. For an existing supplemental plan, record
  `--numeric-answers supplement-planned` and review that handoff.
  Use the separate read-only `check-numeric-supplement-answers` with the original mixed file,
  supplemental plan and separate answered copy; verify that prior
  answers remain unchanged. Use dedicated `export-numeric-supplement-sheet`
  and `import-numeric-supplement-sheet` only after plan fingerprint approval;
  the export contains only new requested records. Once every requested
  new answer is present, `run-numeric-supplement` requires both exact
  reviewed plan and answer-copy fingerprints. Existing answers are for
  fitting only; do not resplit. For separate review, comparison or
  input-range checks use the full original mixed CSV as the pool,
  not the completed copy or worksheet. Never fill missing answers by
  guessing or reuse a previously inspected review as new evidence.
  With a small measurement budget, discuss uniform selection versus selecting
  representatives of different measured inputs. Only put
  `--acquisition representative` into the numerical draft after the person
  chooses that approach; rare cases can be missed. It uses already recorded
  answers, cannot acquire lab measurements, and is not compatible with the
  explicit repeat-preserving workflow. Keep uniform otherwise. Do not choose
  a winning acquisition strategy from inspection of reserved review results.
  Before predicting a new table, the optional `check-numeric-input-range`
  describes range changes against the full original source, not confidence
  or a reason to refuse automatically. To discuss two saved numerical predictors, compare the same separate
  recorded answers with `compare-numeric-models` and both original full
  CSVs. Respect the same input/answer/group roles, verify units and trusted
  exports, and let the owner decide which kinds of error matter.
  Do not treat more closer answers or a smaller average error as authority
  to switch models. If the person wants to examine individual differences,
  opt in to `--locate-differences` for bounded record positions in the
  fingerprinted review table. Never remove a hard example or expose private
  inputs or answers merely because one model did worse.
- Next measurement at a defined interval: [forecast preparation](../../docs/forecast-preparation.md).
  Confirm how far ahead and whether earlier measurements will really be available;
  the current workflow is one-step, not arbitrary future forecasts.
- Category from words: [text preparation](../../docs/text-preparation.md). Ask
  whose writing or which sources the model should work with.
- Category from a picture: [image preparation](../../docs/image-preparation.md).
  Ask which distinctions matter, for example color or local detail. Do not
  silently resize, remove colors, or substitute a representation that loses
  a distinction. Optional image support: install `".[images]"` in the chosen
  venv; the current safe reader needs POSIX descriptor-relative access.

- Category from a short recording: [read-only audio preparation](../../docs/audio-preparation.md).
  Ask which sounds matter and whether new recording conditions must work;
  agree on explicit source choices and the proposed label counts/recipe menu
  before creating a read-only draft. A separately confirmed run can fit/export
  a bounded recording classifier; prediction requires a trusted saved bundle.
  No conversion or playback. Review requires the original full recording set and
  distinct source names plus independently recorded new examples of each category.
  Use the intent contract only after asking whether one sound category per short
  recording is the answer (not personal identity, transcription or sound-event locations).
  Keep other audio ideas as research-only; never turn them into classification.

Before touching personal files, check the **chosen workflow** in that
Python, not just the base installation. Use one of the named routes in
`python -m agentic_automl.doctor --workflow image-classification --language zh`
(substitute the agreed route and language; see [workflow setup checks](../../docs/workflow-setup.md)).
For a discussion that can change or pause, keep one trusted local idea
state with `record-intent-revision`. Record only actual proposals and
explicit changes, not the model's guesses. Use `prepare-current-handoff`
on that state; pass its current revision token only after actual owner
agreement. If a draft or revision is stale, return to the current idea
without falling back to an old token or the stateless command. A new
revision neither confirms the proposal nor starts a trial. For a one-off
saved `draft-intent` without state, use read-only `prepare-handoff`;
its exact draft fingerprint is necessary before an environment check.
Neither token is authentication or training permission. See
[the intent and revision contract](../../docs/intent-discussion.md).
Base `imports_ok` does not establish picture or recording readiness. A
scoped pass is preliminary, not permission to train or a guarantee of
results. If the current machine lacks safe media-folder access, keep the
idea open; do not silently replace its inputs, install WSL, or prompt for
system-level configuration. Offer a public local example only if useful.

Use the mode's own check and reviewed draft (where available), then its run,
prediction and separate review commands from the linked guide. Do not use
`draft-csv` or its `run_arguments` for other kinds of draft. Those experimental
paths use existing answers or an explicitly planned numerical worksheet,
not the active-label acquisition simulator. If
the idea is beyond the implemented scope, keep it as a research question and
discuss what a useful test would look like. Never claim a completed end-to-end
autonomous system just because a local recipe ran.

## Review a table-classification proposal before running

1. Read just the column names if you need them: `check-csv --csv train.csv
   --header-only`. Don't guess targets, categories, groups, or columns
   that should be ignored. If the goal is later batches, ask about the
   chronological order and use [the read-only batch check](../../docs/table-time-review.md).
   If they want a trial proposal, the same guide has the read-only
   `draft-table-time` step: agree on all earlier or latest fitting batch
   and counts before creating it. After explicit confirmation use
   `run-table-time --confirm-draft` and its own prediction command.
   Do not fall back to a random split without the person changing their goal.
   Use the same chosen roles for `check-csv` and
   `draft-csv`. Current CSV support is finite numeric inputs plus up to
   four explicitly declared categorical fields.
2. Run a draft, not a fit. For the public tutorial, from the checkout:

   ```sh
   .venv/bin/python -m agentic_automl draft-csv --goal "Route invented parcels" --csv examples/parcel-routing/training.csv --target route --output runs/first-parcels
   ```

   Explain what it would use, what examples stay aside, and what gets
   saved. If the draft flags an input that encodes the answers exactly,
   ask whether it really exists at prediction time. Do not call this
   proof of leakage, silently remove it, or treat a clean preflight as
   proof that the project will work. Agree on meaningful error limits
   only when the person needs them. For the supported options, use the
   [tutorial's examples](../../examples/parcel-routing/README.md#agree-on-what-counts-as-good-enough).
3. Start only once the plan is approved. Pass the draft's
   `run_arguments` array directly to the same local Python executable
   after `-m agentic_automl`, not through shell evaluation. This pins
   the CSV bytes the person reviewed. If those bytes change, show a new
   draft rather than bypassing the check. Use a fresh output directory;
   never delete a prior run to make room.

## Review and take home

Read the real `report.json` before quoting results. Explain misses
and limits in terms of the person's task, including unmet goals. The
budget counts training labels; validation labels are separate. One
run is not evidence of general superiority.

For the original table classifier, offer
`check-bundle --bundle ./run --csv new.csv` before prediction. It checks
saved versions and format without loading the model; use the other
workflows' own documented checks for their different bundle formats. It does not confirm measurement
units, trust, or quality. Load only a model the person created and
trusts. Keep reports and exports local unless they choose to share
them; they can contain private goals, field names, or training-derived
examples.
