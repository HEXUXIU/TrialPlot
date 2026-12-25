# Equal-label-budget acquisition control

**Scope:** A standalone CPU simulation of label requests to a pre-labeled pool, not a benchmark of the complete Agentic AutoML CLI or a claim of state of the art. This control was independently implemented with scikit-learn 1.8.0, NumPy 2.3.5, and SciPy 1.17.0. Built-in datasets eliminate external transfer, accounts, labels from a human, or API spend. The Wisconsin dataset here is a machine-learning test, not clinical validation.

## Reproduce

```sh
python -m pip install 'scikit-learn==1.8.0'
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python label_budget_control.py
```

Raw results: `label_budget_control.jsonl`. Each of the first three lines is an object containing dataset name, summary, and raw [split seed, strategy, total labels, balanced accuracy fraction] records. Last line is a JSON object with measured total process-body seconds (not whole application latency). Python's split and learner seed are identical; three strategies reuse the exact same initial set per split, as well as the same learner and test set.

For each dataset and split seed 0–14, independently fix a stratified 80% pool, 20% locked test split. Choose the common first labeled subset stratified within the pool **using its already-known labels**; this deliberately gives a class-covered simulator start, not a demonstrated unlabeled cold start. The acquisition strategies never use remaining labels to select, and the test partition never feeds model fitting, normalization, or selection. For each strategy, fit the same StandardScaler + logistic regression pipeline after each acquisition batch. Scoring is balanced accuracy on the fixed test partition. Uniform samples the fixed seed-shuffled acquisition pool in order. Entropy ranks by descending posterior entropy and margin by smallest top-two posterior gap; ties keep pool order. Each method receives the same total labels at every checkpoint. This implementation does not remove pre-existing similar rows between splits; it does not claim realistic duplicate, subject, or temporal shift testing. This is repeated holdout on small overlapping datasets: split-bootstrap intervals express paired run variation, not independent-dataset 95% guarantees, and comparisons across multiple checkpoints are exploratory.

## Results

| Dataset | Total labels | Uniform | Entropy | Margin | Entropy − uniform, 95% paired split-bootstrap interval (pp) |
|---|---:|---:|---:|---:|---:|
| digits | 40 | 80.17% | 80.17% | 80.17% | [0, 0] |
| digits | 100 | 88.35% | 84.94% | 88.34% | [-5.416, -1.481] |
| digits | 200 | 92.69% | 90.38% | 93.83% | [-2.876, -1.678] |
| digits | 400 | 94.92% | 95.57% | 96.36% | [-0.112, 1.41] |
| wine | 15 | 96.08% | 96.08% | 96.08% | [0, 0] |
| wine | 30 | 96.83% | 97.15% | 96.77% | [-0.852, 1.561] |
| wine | 60 | 97.72% | 98.67% | 98.29% | [-0.291, 2.016] |
| wine | 100 | 98.57% | 98.44% | 98.44% | [-1.079, 0.794] |
| cancer | 20 | 92.63% | 92.63% | 92.63% | [0, 0] |
| cancer | 40 | 94.07% | 96.36% | 96.36% | [0.589, 3.988] |
| cancer | 80 | 95.80% | 97.35% | 97.35% | [0.509, 2.685] |
| cancer | 160 | 96.76% | 97.53% | 97.53% | [0.351, 1.19] |

Findings: entropy hurt the digits 100/200-label checkpoints while helping the binary data, so do not use a single favorable dataset to claim a universal label efficiency gain. Margin was higher on digits at 400 labels (96.36% vs 94.92%) but that comparison was exploratory; choose policy on validation-only data, not this benchmark retrospectively. Entropy and margin have the same binary ordering because both rank by distance to a 50/50 posterior (up to ties). These familiar datasets and small budgets do not validate external data discovery, effects of an LLM planner, multi-modal capability, or resistance to data leakage.

## Next evaluation gates

1. **Product smoke:** versioned inputs and hashes, user request to persisted model/predictions; post-training reload equivalence. Separately report the first pass, deterministic replay, and a truly authenticated OMP/LLM run. Exercise invalid task, untrusted dataset metadata isolation, insufficient data, interrupted run and unrecognized dataset.
2. **Narrow label efficiency:** lock a suite before development, add a multiclass and a shifted/temporal split, select acquisition policy using a separate validation slice, and compare random, margin and entropy at equal budgets. Log every acquired id, refusal, model/training time, data fetch, token spend, payload bytes and runs. Compare a strong same-budget AutoML control. Publish raw per-task results, paired intervals, all failures, and precise software/hardware settings; avoid claiming superiority if intervals or held-out task coverage do not support it.
3. **General AutoML SOTA:** run fixed release/split of [official MLE-bench](https://github.com/openai/mle-bench#benchmarking) (Lite 22, full 75), three or more seeds, Any Medal mean ±SEM, no agent access to labels or grader feedback; keep model checkpoint/prompt/token budget, time, hardware and tool access matched or disclose the differences. Compare MLEvolve and a simple same-LLM harness. For multimodal raw-data use [MLZero MAAB](https://github.com/autogluon/autogluon-assistant/tree/main/maab) with separately labeled success/mean rank metrics. A small CPU fixture cannot establish either benchmark result.


See also: [copied rows and the annotation budget](COPY-BUDGET-PROBE.md).

[Cold start versus a privileged known-answer start](KNOWN-LABEL-START.md):
paired Digits development control; same count does not mean same start information.

[Wine cold-start unit sensitivity](WINE-COLD-START-UNITS.md): same-budget
selection changes when scale changes, even with identical physical measurements.

See also [native-class first-batch coverage](NATIVE-CLASS-COVERAGE.md),
a fixed-pool probe with an exact uniform-sampling reference and no model scoring.

[First-batch coverage versus downstream fit](NATIVE-FIRST-BATCH-FIT.md):
fixed-development-split follow-up; full class coverage did not imply
a good score on either task.

[First-batch policy selection at its actual label cost](NATIVE-FIRST-BATCH-SELECT.md):
counting all labeled candidates changes the comparison with a simple uniform draw.

[A fixed mixture without extra labels](NATIVE-FIRST-BATCH-MIX.md): round-robin
sample choices did not reliably improve a single equal-budget first fit.

[First-batch cluster representatives](NATIVE-FIRST-BATCH-CENTERS.md):
a larger gain on the reused Digits development split than earlier fixed
mixtures, less consistent on Wine. A feature-only first batch, not a
confirmatory result or a change to the product default.

[First-batch cluster representatives across development writers](PENDIGITS-FIRST-BATCH-CENTERS.md):
unchanged policy on the existing PenDigits training-cohort writer folds.
No official test score or new confirmatory dataset.

[PenDigits marginal continuation](PENDIGITS-FACILITY-CONTINUATION.md):
five writer-disjoint development folds; continuation improves over entropy
and reclustering, but falls short of one-shot clustering at 40 labels.
The official holdout remains unopened.

[PenDigits reference compression](PENDIGITS-REFERENCE-PROBE.md):
subsample the coverage reference set, not the candidate set; record the
measured compute/array savings and accuracy loss separately.

[Exact grouped refresh](FACILITY-GROUPED-REFRESH.md): reuse temporary row
storage and batch stale heap refreshes without changing any greedy choice;
measure the additional candidate evaluations against selection latency.

[HTRU2 scientific rare-candidate first batch](HTRU2-FIRST-BATCH.md):
matched same-table folds on real UCI pulsar candidates; geometry
improves rare-class discovery but raw farthest is a negative control
for downstream accuracy. No claim about unseen physical sources.

[HTRU2 bounded scarce-answer recovery](HTRU2-READINESS-RECOVERY.md):
target-focused ranking clears count shortfalls faster but has worse
downstream scores than uncertainty. Separate readiness from accuracy,
and never automatically spend additional labels.

[HTRU2 gated sequential recovery](HTRU2-GATED-RECOVERY.md):
stop high-target acquisition at the observed count threshold, then
switch to uncertainty. Recovers part of the quality loss, but still
trails uncertainty and incurs more fits than fixed-batch ranking.
No automatic retry, product default, or confirmatory claim.

[Continuous numerical outcomes on UCI Energy Efficiency](ENERGY-REGRESSION-DEV.md):
first development regression probe, compare simulated known vs withheld
geometry families, same acquisition counts, fixed numerical predictors.
Geometry coverage is not synonymous with prediction quality. This is
research, not yet a supported TrialPlot regression workflow.

[Concrete whole-mixture intervals](CONCRETE-INTERVAL-DEV.md):
same fit and calibration groups, row residuals versus group maxima.
Report observed record and whole-group coverage alongside interval
width; no product feature or engineering-use claim.

[Adaptive whole-mixture intervals](CONCRETE-ADAPTIVE-INTERVAL.md):
tree-prediction spread as a scale with group-max calibration.
On reused concrete data this failed to give a consistent width
and coverage improvement; no product default change.

[One-hour demand forecasting](BIKE-FORECAST-DEV.md): real public
hourly bike data, exact historical lags and time-ordered reviews,
contrasted with a deliberately invalid equal-count future-data
control. No supported time-series feature or deployment claim.

[Residual forecasting and analytical blending](BIKE-RESIDUAL-DEV.md):
matched historical windows, fixed recipes and a validation-only
weighted-median blend. The blend improves four reused monthly
development reviews, residual recipes lose selection; compute cost
increases and independent validation remains needed.

[Implicit gradient geometry and log-det development probe](GRADIENT-LOGDET-DEV.md):
180 matched-label, zero-class-oracle starts; meaningful Digits diversity
gain, no consistent advantage over simpler alternatives across all three
reused datasets. No default or SOTA claim.

[Seoul rolling residual menu](SEOUL-ROLLING-MENU-DEV.md): four earlier
time-ordered development windows, identical available observations and
validation-only recipe selection. Mean MAE 32.96% lower and selected
estimators smaller, but extra fitting cost and one reused source; not
a product default or general forecasting claim.
