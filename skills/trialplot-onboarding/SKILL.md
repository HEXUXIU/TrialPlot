---
name: trialplot-onboarding
description: Help a beginner install and run TrialPlot for the first time, try its local demo, or train a classifier on a labeled local CSV. Use when the person has no Python environment or wants practical help interpreting a TrialPlot run.
---

# First successful TrialPlot run

Lead with what the person can do now and what success looks like. Explain jargon only when asked. With access to their chosen computer, check the setup yourself before asking them to install anything. Otherwise give one copyable block for their shell at a time.

## Choose the shortest path

- If they want to try TrialPlot, use the included handwriting example. Do not ask for an account, API key, GPU, or dataset. If they want to see the CSV workflow before using their own data, use the bundled `examples/parcel-routing/README.md` walkthrough.
- For their own data, use a labeled CSV with finite numeric features, or explicitly name up to four categorical features with `--categorical-column`. Do not guess which fields are categories, targets, or groups. Do not infer the model is reliable for unseen category values. Inspect only what is necessary: use `check-csv --csv train.csv --header-only` to see the ordered column names before checking any data records. Ask only what is missing and affects the run: what to predict, which column holds the answers, or which mistake matters more. Do not ask for error costs for the demo. For a real two-label trial, use the optional binary rule only after the person identifies the label to flag and confirms how much worse a miss is than a false alarm. Do not imply an arbitrary multiclass cost matrix is supported.
- Do not upload data, goals, scores, or models or enable a remote planner or dataset by default. Installation downloads the software and dependencies; the built-in demonstration works offline afterward. Do not install globally, alter system settings, or start a paid service.

## Set up

Identify the OS/shell, repository and available runtime. Check `python3 --version` on macOS/Linux or `py -3 --version` on Windows; use TrialPlot's Python 3.10+ requirement. Prefer an existing local checkout or extracted release. If none exists and Git is present, clone the official public repository:

```sh
git clone --branch sota-week https://github.com/HEXUXIU/TrialPlot.git
cd TrialPlot
```

With compatible Python, run from the checkout root. On macOS/Linux:

```sh
python3 -m venv .venv
.venv/bin/python -m pip install .
.venv/bin/python -m agentic_automl run --goal "Recognize handwritten digits" --budget 200 --batch-size 50 --output runs/first-digits
```

On Windows PowerShell:

```powershell
py -3 -m venv .venv
.\.venv\Scripts\python.exe -m pip install .
.\.venv\Scripts\python.exe -m agentic_automl run --goal "Recognize handwritten digits" --budget 200 --batch-size 50 --output runs/first-digits
```

If Python or venv is missing, report the specific blocker. Do not install system packages or claim that a container image is available.

## Own CSV and results

Use the same local venv executable. Check the CSV before training; this reads local data without fitting or writing outputs. Use the returned budget range and a fresh output directory. Passing the check does not mean the available data can answer the person's question.

```sh
.venv/bin/python -m agentic_automl check-csv --csv train.csv --target category
# Use 100 only if it falls inside the reported range.
.venv/bin/python -m agentic_automl run --goal "Classify returned items" --csv train.csv --target category --budget 100 --output runs/first-returns
```

On failure, show the shortest relevant error and one fix; never delete prior runs to clear an output conflict. For success, read the actual `report.json` before quoting numbers. Point to that report, `split.npz`, and `model.joblib`. Explain that the budget counts training labels only; validation uses separate labels. A single run does not establish superiority. If using the shipped paired benchmark, identify its dataset and budget; the critic narrowly led on Digits and random led on Wine, not a general win. Do not claim SOTA. The report may contain private goal text; share only with approval. If helping with prediction, load only models the person created and trusts.
