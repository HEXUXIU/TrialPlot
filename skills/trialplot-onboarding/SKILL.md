---
name: trialplot-onboarding
description: Help a beginner set up TrialPlot, try its offline example, or agree on, run and verify a local CSV classification trial.
---

# First successful TrialPlot run

Talk about the person's idea and what a useful answer would look like.
Handle the commands yourself when their chosen computer is available.
Explain technical terms when asked, not as a prerequisite to trying.

- **Just trying it:** use the fictional parcel files in
  [the walkthrough](../../examples/parcel-routing/README.md). Do not ask
  for their data, an account, a GPU, or an API key.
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
installed environment with `python -m agentic_automl.doctor`. TrialPlot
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

## Review the proposal before running

1. Read just the column names if you need them: `check-csv --csv train.csv
   --header-only`. Don't guess targets, categories, groups, or columns
   that should be ignored. Use the same chosen roles for `check-csv` and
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

Offer to check a copy with `check-bundle --bundle ./run --csv new.csv`
before running predictions. It checks the saved versions and table
format without loading the model. It does not confirm measurement
units, trust, or quality. Load only a model the person created and
trusts. Keep reports and exports local unless they choose to share
them; they can contain private goals, field names, or training-derived
examples.
