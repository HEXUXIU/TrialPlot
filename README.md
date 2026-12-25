# TrialPlot

![TrialPlot field notes: an orange plot marks the next batch of examples to label.](docs/media/trialplot-banner.svg)

**Which examples should you label next?** TrialPlot trains a tabular classifier, spends a fixed training-label budget in batches, and exports the fitted model alongside the split and score. Compare what happens when a learner asks for examples instead of drawing them at random.

[中文速览](docs/zh-CN.md) · [Paired results](benchmarks/active-learning/CLI-BENCHMARK.md) · [Design notes](docs/product-positioning.md)

## Start here

- **Try the whole journey without your own data.** Follow the [fictional parcel walkthrough](examples/parcel-routing/README.md) ([中文](docs/first-parcel-zh.md)). Review a draft before training, keep the model, and try it on two new examples.
- **Try a table with words as well as numbers.** The [art materials example (中文)](examples/art-materials/README.md) uses material and crease count. It shows how to spot an unfamiliar value without changing the fitted model.
- **Imagine a small scientific measurement project.** [Paper drying (中文)](examples/paper-drying/README.md) uses fictional observations to go from a reviewed measurement plan to a local numerical model and a separate review. No real experiment is claimed. [Continue with existing answers (中文)](examples/paper-supplement/README.md) demonstrates planning only the additional measurements, preserving prior values and training after confirmation.
- **Just look around.** [Five screens from the research table (中文)](docs/design/first-look-zh.md) is a tour of the design. These are static mockups, not screens you can use to train.

The working preview runs locally and does not require a hosted model.
The new [local browser research desk](docs/web-desk.md) supports the first
interactive idea discussion, saved state and environment check. The remaining
training workflows in this branch still use the local CLI; a complete
conversation-led workspace remains the product direction.

Before bringing files, [agree on what useful answer means](docs/intent-discussion.md).
A read-only intent draft records proposed choices and identifies one missing
question; it does not infer or authorize the task. Optionally, [save and reopen
the current local idea](docs/intent-discussion.md#come-back-to-the-same-research-desk)
without retaining a separate draft file. The desk now also connects
[reviewed public sources to one separately confirmed local trial](docs/intent-discussion.md#run-the-exact-desk-proposal-after-explicit-agreement)
for the three supported table/forecast routes. It is a CLI workflow, not
the proposed interactive research room.

### What you can make in this development branch

- **Choose among answers from a table:** the active-label workflow below, or the [explicit chronological batch workflow](docs/table-time-review.md) for later measurements.
- **Predict a number:** [local numeric prediction](docs/numerical-prediction.md).
- **Estimate the next observation in a regular time series:** [one-step forecast](docs/forecast-preparation.md), with the earlier measurements supplied. Try a [reviewed public historical hourly series](docs/public-data.md#historical-hourly-rental-counts-a-separate-rolling-forecast); not unrestricted future forecasts.
- **Assign a category to a text record:** [local text classification](docs/text-preparation.md), with a bounded vocabulary and a user-reviewed source split.
- **Assign a category to a picture:** [local image classification](docs/image-preparation.md), optional Pillow support, explicit small image preparation and feature choices. The [500×500 leaf-photo example](docs/results/beans-square-development-2026-12-24.md) is real but not a reliable disease recognizer.

A separate [bounded recording classification preview](docs/audio-preparation.md) supports a local check, reviewed draft, confirmed fit/export, saved-bundle prediction and an explicitly source-separated review.

These experimental workflows run from local labelled data, allow a reviewed
draft, fit a bounded model and support later local prediction/review. They
do not autonomously collect all data, train arbitrary architectures or
guarantee the intended result. Only the original table-classification path
currently includes simulated active label acquisition. The new workflows
are not evidence of SOTA or a deployed VibeML interface.

## First run

Git and Python 3.10+ with `venv` and `pip`; no GPU, API key or model subscription. Cloning and installation normally require internet. Run from macOS/Linux (or WSL):

```sh
git clone --branch sota-week https://github.com/HEXUXIU/TrialPlot.git
cd TrialPlot
python3 -m venv .venv
.venv/bin/python -m pip install .
.venv/bin/python -m agentic_automl doctor --language zh
.venv/bin/python -m agentic_automl --help
.venv/bin/python -m agentic_automl run --goal "Recognize handwritten digits" --budget 200 --batch-size 50 --output runs/digits
```

The doctor runs tiny in-memory calculations and native input checks, not a model fit. It reports exact installed component versions, optional image support, and whether an explicitly supplied local discussion executable/GGUF header is present (not whether the model can run). No account, network, installation, or personal samples are used. Add `--require-images` when image support is necessary. The local desk also offers this check before recording an idea.

For PowerShell and assistant-guided setup, see the [onboarding skill](skills/trialplot-onboarding/SKILL.md). In later examples, either activate your virtual environment or replace `agentic-automl` with `.venv/bin/python -m agentic_automl`.

For the optional image workflow, install the same local checkout with `.venv/bin/python -m pip install ".[images]"`. It uses bounded PNG/JPEG inputs and currently needs POSIX descriptor-relative file access.

The digits data ships with scikit-learn; after installation this run works offline. Use a **new** output directory for each trial. Open `runs/digits/report.json` to see the choices and final score. Its `held_out_baseline` compares the fitted model with always predicting the most common acquired label. Both use the same test rows. The report also shows, for each anonymous class, how many held-out examples it saw and how many it got right. A small sample can give a misleadingly good (or bad) result. Class indices follow the saved estimator’s local class order; class names are not added to the report, but counts may still be sensitive. A tie or loss in balanced accuracy is a reason not to trust the model’s score alone; a win on one split does not establish usefulness. The same directory contains `split.npz` (split indices), `model.joblib` (fitted model), and `model-manifest.json` (prediction command, ordered input columns and recorded runtime versions). Before sharing, review the manifest for private column names and the report for private goal text. Some fitted models, such as SVMs, can retain training-derived examples; treat the model itself as potentially sensitive.

## How a trial works

1. **Choose data.** Supply a classification goal for a small, known catalog, [review a pinned public data source](docs/public-data.md), [search a public dataset-name directory locally](docs/public-discovery.md), [optionally find related titles from a multilingual idea with a reusable local index](docs/public-discovery.md#optional-semantic-title-index), or bring a labeled CSV with numeric or [explicit categorical columns](#explicit-categorical-columns). An experimental [local source suggestion](docs/public-data.md#optional-local-idea-to-source-suggestion) can match an idea to the reviewed source/answer choices or defer, without downloading or fitting. In the [guided source discussion](docs/public-data.md#guided-source-discussion-keep-the-original-idea), explicit input, answer and evaluation choices preserve the person’s original goal through preparation and a later separately reviewed trial. The offline goal matcher is deterministic. An optional [Oh My Pi planner](integrations/omp/README.md) can propose a dataset and acquisition policy; it sees the goal and catalog, not the rows or holdout scores. An experimental [local catalog proposal](docs/local-catalog-planner.md) can suggest a label-selection strategy for an explicitly chosen offline dataset; review it before training.
2. **Spend labels.** The runner compares eligible scikit-learn learners on validation data. From a pre-labeled simulation pool, it requests batches at random, by uncertainty (entropy), or with the **critic**: uncertainty weighted toward classes the current model gets wrong on validation.
3. **Score once, keep the evidence.** The test split stays out of model and acquisition decisions. The report, split indices and fitted model stay local. The budget covers **training** labels, not the separate validation labels used for selection.

### Try an example with local CSV files

If virtual environment setup fails because Python is missing `ensurepip`, see the [tested Linux setup with uv](docs/local-setup-with-uv.md), including an offline reinstall from a prepared cache.

The [invented parcel-routing example](examples/parcel-routing/README.md) walks through preflight, training, export and prediction. It runs offline after installation and uses no real parcel or customer data. It also shows how to check the exported model against examples you chose, without training again.

### Bring your own data

If the model needs to work on later experiments, [review chronological batches](docs/table-time-review.md) before proposing a split. A separate reviewed draft and local runner support this chronological experiment. Do not substitute the default random split when time order matters.

Not sure which column contains the answers? Run `agentic-automl check-csv --header-only --csv train.csv` to list the column names in a valid header without reading the data records. It stops at a 64 KiB header limit. It runs locally; check the names before sharing them. It does not choose your target or tell you whether the data is suitable for training. Use full preflight with your chosen target next. If measurements exist but answers are entirely blank, the experimental [first-answer suggestions](examples/parcel-routing/README.md#if-you-have-measurements-but-no-answers-yet) can identify candidate records to review, without training. If you are continuing a previous suggestion, [verify the answered copy and plan the next batch](examples/parcel-routing/README.md#continue-without-asking-for-answers-you-already-provided) in one read-only step.

```sh
agentic-automl check-csv --csv train.csv --target category
agentic-automl run --goal "Classify returned items" --csv train.csv --target category --budget 100 --output runs/returns
agentic-automl predict --model runs/returns/model.joblib --csv new.csv --trust-local-model
```

The first command checks the format and split sizes, and reports class counts and the training-label budget range without training or writing files. It does not measure how useful the data is for prediction. Set an explicit run budget inside that range; the default of 400 may be too large. Training features must be finite numbers; prediction columns must match the training feature names and order. Only load model files you created and trust: Joblib uses pickle. Reports include your goal text; review before sharing. For CSV runs, `split.npz` includes `canonical_to_csv_record`: index it by an acquired, validation or test index to get the zero-based data record in the original CSV (header excluded, first occurrence kept). These are parsed records, not physical line numbers.

If preflight says an answer category has too few distinct inputs, explicitly inspect the saved labeled CSV with:

```sh
agentic-automl check-csv --csv train.csv --target category --answer-summary
```

This read-only summary lists the existing answer **names**, their counts after the same duplicate and conflict rules used in training, and how many additional distinct inputs with each confirmed answer would clear the eight-record minimum. It cannot discover categories absent from the file, estimate how many annotation requests will find those answers, or establish a valid split or reliable model. It supports the same named group, ignored and categorical columns; no split or training takes place. The report pins the input bytes by SHA-256 and contains answer names, so review it before sharing. Default preflight still omits answer names.

If the check says it ran out of memory, no training started and no partial check was reported. Retry with more memory available to the process, or check a smaller copy as a separate trial. A successful check of the copy does not validate the full file.

For the one remote catalog entry, UCI Seeds, downloading is opt-in: run `agentic-automl run --goal "Classify wheat kernels" --allow-public-data --budget 100 --output runs/seeds`. The runner checks a pinned checksum. [Dataset and attribution](https://doi.org/10.24432/C5H30K).

### When the answer is a numerical measurement

The experimental [numerical prediction preparation](docs/numerical-prediction.md)
now checks one continuous target with explicitly named measurement columns
and optional whole-sample groups. It proposes a split without training
or treating exact numeric answers as separate categories. After review,
`run-numeric` can fit a bounded single-target local model, compare three
fixed recipes on validation, score the selected model on reserved records,
and export it for `predict-numeric`. A separate measurement workflow
can propose a small set of future answers, verify a partially filled copy,
and train only when every requested answer has arrived and the reviewed
fingerprints are explicitly confirmed. Experimental: numeric inputs only,
bounded uniform or representative acquisition, not general autonomous regression.

### Explicit categorical columns

For a local CSV only, repeat `--categorical-column COLUMN` in full preflight and training for each string-valued feature. Without the option, features still have to be numeric. Target and group columns cannot be categorical features. Category values are case-sensitive and kept as written; blank values error, and no value is imputed.

This mode allows up to four categorical columns, 64 numeric columns and 20,000 records. The encoder learns only from acquired training rows at each fit. It uses at most 16 indicators per column, may combine rare acquired values, and gives a category never seen during fit an all-zero block. A successful prediction for an unseen category is not evidence of reliability for that category.

Prediction uses the saved schema and encoder without refitting. Keep the same feature columns in order and omit target and group. Avoid sharing the trusted local model bundle: it can retain acquired category values.

If TrialPlot reports a record with broken quoting, check the indicated physical line in the CSV or export the original table again as UTF-8. A quoted field may span several lines; the message points to the start of that record. TrialPlot does not guess what a broken quote meant or print the record contents.

### Keep repeated subjects together

If multiple rows come from one person, device, or other unit you need to keep together, add a nonempty group ID to every training row. Then use the same group column and seed in both commands:

```sh
agentic-automl check-csv --csv train.csv --target category --group-column subject_id --seed 17
agentic-automl run --goal "Classify returned items" --csv train.csv --target category --group-column subject_id --seed 17 --budget 100 --output runs/grouped
```

Set the budget to a value returned by preflight. Group IDs are never predictor inputs; leave their column out of the prediction CSV. Each group goes entirely into one split. Group sizes and split proportions may vary. Both commands refuse to continue if the grouped splitter cannot place every class in all three splits, or if identical feature rows occur under different group IDs. Grouping is only as good as the IDs you provide; it does not discover related rows automatically. The report includes the group column name, counts per split and a partition fingerprint, but not the ID values. Indices in `split.npz` address rows after dropping exact duplicates (first occurrence kept), not line numbers in the original CSV.

## Set a minimum score

For a new trial, you can add `--min-balanced-accuracy 0.90` to `run` to check whether the held-out balanced accuracy reaches 90%. Set the threshold before running. The report shows `acceptance.status` as `met` or `unmet` (equality counts as met). Both outcomes export the bundle and exit successfully if the run itself succeeded. Without the option, the report makes no acceptance claim. The check never changes training or retries; use a fresh independent test set if you revise the model after viewing this result.

## Choose a binary decision cutoff

For a two-class task, choose which label you want to flag. If missing it costs five times as much as a false alarm, add `--positive-class returned --false-negative-cost 5` to the training command. This makes a missed positive cost five false alarms. Give both options or neither. The fitted learner and label acquisition stay unchanged. The cutoff minimizes the weighted count of mistakes on validation only; ties prefer fewer positive calls, and a null cutoff means no positive calls.

Open `binary_decision` in the report for false-negative and false-positive counts and their respective denominators on the same held-out records, with and without the cutoff. `predict` uses the saved cutoff; `test` and `acceptance` evaluate the exported rule so they describe what `predict` actually does. The `predicted_positives` count includes every flagged case, justified or not. If flagged cases go to review, that is the number sent in this batch; `false_positives` is only the unnecessary subset. Set `--validation-max-flagged 5` to require no more than five flags when choosing the cutoff on validation. This counts correct flags too, keeps equal scores together, and stops without an export or final score if the requested validation limits cannot be met. It does not cap or forecast flags in future batches. These scores are not assumed to be calibrated probabilities. This check does not establish future performance or justify using the tool for a high-stakes decision.

You can also agree on two error-count limits before running: add `--max-misses 1 --max-false-alarms 3` alongside the two binary decision options. The report records each count, how many examples could have produced that error, and whether it met its limit. Both limits must be met for the combined check to pass; equality counts as met. These counts describe this held-out batch, not a rate or a forecast. Missing a goal doesn't change the fitted model, retry training, or stop local export. If you change the plan, evaluate it on fresh examples.

## What the controls say

Mean held-out **balanced accuracy**, fixed ExtraTrees learner, five paired seeds per dataset. Every policy saw the same split and initial labeled rows at each seed.

| Dataset | Training + validation labels | Random | Entropy | Critic |
|---|---:|---:|---:|---:|
| Digits | 200 + 360 | 93.52% | 94.53% | **94.60%** |
| Wine | 75 + 36 | **98.97%** | 97.46% | 98.49% |

On digits, the critic gained 1.08 percentage points over random, but only 0.07 over entropy. On wine, random was best. These **30 CLI runs** show why a random control belongs in every trial, not that the critic is universally better. [Protocol and per-seed results](benchmarks/active-learning/CLI-BENCHMARK.md) · [Raw run records](benchmarks/active-learning/cli_paired_control.final.jsonl).

## Scope

The runner deduplicates exact feature rows. It splits by row unless you pass `--group-column`; use grouped splitting for repeated measurements from the same person, specimen, device or batch. If there are too few groups, the error gives counts without printing group IDs or answer names. Passing the minimum counts does not guarantee a split can be found; TrialPlot does not fall back to splitting a group. To see coverage without trying a split, use [the group summary](examples/parcel-routing/README.md#count-groups-without-making-a-split). [Synthetic leakage check](benchmarks/active-learning/GROUP-SPLIT-CONTROL.md).

This MVP studies **pool-based tabular classification**, not arbitrary web collection or general autonomous ML. Its OMP integration was tested through an SDK session and a deterministic loopback provider, **not** a hosted LLM quality comparison. Label decisions are simulated on already annotated data; the class-covered starting pool is not a blind cold start. No leaderboard or SOTA claim.

[Benchmark gates](docs/benchmark-gate.md) · [Release notes](docs/release-notes.md) · [MIT license](LICENSE)

```sh
python -m unittest discover -s tests -v
```

### Private images on the local desk

After confirming an image-classification idea, choose 2–8 already-labeled groups of
PNG/JPEG images, then select **只核对这些图片**. The desk compares both file bytes and
decoded pixels and flags identical pictures placed in different classes. It sends
only the selected bytes and optionally your own distinct category names to the local desk, never file names or directory paths. Leave all category names blank for anonymous numbered classes. Staging
files are removed after the check; the aggregate report disappears on refresh.
This is not a training run or a test of near-duplicate/source independence.
Install the optional image support (`pip install '.[images]'` in a source checkout).

After checking the image snapshot, the owner can also draft a trial with explicit
image size/color representation, per-class validation and final-review counts
and decisions about exact repeats. The native planner refuses conflicting labels
unless the owner explicitly excludes the entire conflicting pixel group; original
photos remain untouched. The snapshot receipt binds the selected bytes and their
class/order and any supplied category names. Changed names or selections must be audited again. The desk reports per-class
training-pool, validation and final-review counts, but still does not fit/export
an image model or persist an image snapshot at the drafting step. No guarantee of source independence.

A separate **确认这个方案，开始本地训练** action now fits the native fixed-grid
recipes on a chosen equal per-class budget. The exact plan and snapshot must match;
validation selects the recipe, final review is kept out of selection. The returned
ZIP includes the verified model, native manifest, empty prediction CSV template
and guidance. If you named the groups, it also includes class-labels.json (the native zero-based code-to-name mapping linked to the model fingerprint); category names may themselves be private. The ZIP is temporarily in local program memory, not a public service;
download before refreshing or changing the selection. Training photos are staged
temporarily and removed, but the fitted model may retain training-derived image
information. Keep it private unless reviewed; only load trusted Joblib files.

The completed local image trial also provides an explicit **用这份模型判断新图片**
action. Choose unlabelled PNG/JPEG pictures (up to 64, 2 MiB each, 6 MiB total).
The session retains only exact decoded-pixel fingerprints of the audited images
to refuse their reuse, not the pictures themselves. Duplicate photos in a request
are refused. Predictions use the verified in-memory ZIP and the original native
input checks and model, with the confirmed class names shown when provided; no fit, filenames, true answers, or additional accuracy claims.
The UI lists predicted numbered categories in selected-file order. Results and
fingerprints are not written to disk; download the model before changing tasks.

For a completed private text classifier, **用这份模型判断新文字** accepts up to
32 explicitly entered text records (32 KiB total). It uses the exact verified
local model and native text conversion. New text records stay in memory. Normalized duplicates, including any previously
audited text, are refused; exact normalization does not establish source or
semantic independence. Only the predicted owner-defined labels are displayed
after the explicit action; text is not added to the stored training table or sent
elsewhere, and there is no fitting or accuracy claim during prediction.

Completed private table classifiers and numerical predictors support direct
measurement entry on the local desk (up to 64 columns and 32 records). Use the
saved feature names, order, numeric/category types and original measurement
units; the owner explicitly confirms those units because TrialPlot cannot infer
or convert them. Native parsing rejects incompatible cells, reused audited
inputs and duplicates; unknown fitted categories are disclosed without echoing
the raw values. Results are the exact current model's predictions, not accuracy
scores. New records stay in memory and are not written or used for training.

Completed private rolling forecasts can be used directly in the local desk.
**看看下一次预测需要什么** previews the first timestamp after the original
audit; the owner can choose a later timestamp on the same saved grid and review
the exact prior observations that would be required. Values already in the
audited source are used without displaying or changing them. For later rolling
steps the immediately preceding observation must also be genuinely available,
even when lag one is not a fitted feature. Missing observations are entered
explicitly with a same-unit and actually-observed confirmation. No future
exogenous data, recursive estimate, multi-step horizon, inferred unit conversion,
raw-input storage, or new fit is supported. The output is one model estimate,
not an uncertainty interval or an accuracy promise.

If you do not have samples yet, the local desk now offers two reviewed
practice-only sources for the previously uncovered text and picture workflows.
The English sentiment example is [UCI Sentiment Labelled Sentences](https://doi.org/10.24432/C57604)
(CC BY 4.0). Choose the exact manually downloaded archive, verify its pinned hash
and three text members, then explicitly keep the converted local table. Set
文字 as text, 类别 as answer, 来源 as collection, ignore 资料出处 (the embedded attribution), and choose your review design.
Retain the displayed source citation and licence if sharing derived work.
The picture example uses the [UCI optical digits](https://doi.org/10.24432/C50P49)
buffer distributed with [scikit-learn load_digits](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html).
Check its canonical source hash, select a 40-image 0/1 practice subset, then
explicitly put the verified PNGs into the two image groups. No external
download, training, semantic task matching or independent-source guarantee
is implied. All five web workflows now have a reviewed practice-data path.
