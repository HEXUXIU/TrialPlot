# TrialPlot bounded Agentic AutoML benchmark

## Scope and comparator

Measure whether the TrialPlot scaffold improves held-out tabular classification quality over a bare, competent agent using the **same checkpoint**, under equal caps. This is a starting gate, not a leaderboard submission.

- **T:** TrialPlot, with its state, critic, and structured search.
- **B:** Same pinned model, decoding parameters, dataset brief, validation interface, isolated Python environment, installed libraries, and resource limits. Give B an explicit objective and permission to inspect data, implement candidates, evaluate, and choose its final model. Do not give B TrialPlot's state machine, critic, or prior traces. Freeze both prompts before confirmation.
- **F:** A fixed, strong tabular baseline (pinned FLAML or AutoGluon preset) under identical CPU/wall/RAM and data limits. Report separately: F does not identify the causal effect of the agent scaffold.
- If no shared free model is available, mark the same-model experiment blocked. Deterministic or scripted agents can debug the harness, not replace B.

## Freeze, counterbalance, run

1. Select at least 12 eligible public IID classification datasets using declared criteria before observing scores; include binary and multiclass examples stratified by size and missingness. Disjoint development datasets may be used to design the scaffold. Pin task versions, row IDs and content digests; record ineligibility reasons before runs.
2. For each dataset use three distinct outer official folds where available. Derive identical inner train/validation data and label-pool IDs for both methods inside each outer training fold. All arms see the same sources; order or aliases must not encode labels. Preprocessing learned from data fits only on allowed training data. Grouped or temporal datasets require a separate group/time protocol and are excluded here.
3. Pair runs by dataset, fold, and seed. Counterbalance T→B versus B→T across the **suite** (seeded permutation and alternation within strata; counts differ by at most one per stratum). Do not swap train with test. Never share histories or caches across arms. Freeze prompts, package/backend versions, caps, and manifests before the first confirmation run.
4. Run in fresh isolated processes. Agents get train/validation and, only for a separately reported active-label track, an unlabeled pool plus identical label oracle caps. Test features and labels stay evaluator-side. Require a runnable fitted pipeline, not test predictions. Evaluate one committed artifact per cell after all paired choices are finalized; no leaderboard/test feedback during optimization. Public folds may be present in model pretraining: use a newly sealed licensed holdout before claiming robustness to contamination.
5. Record every attempted cell, including timeout, crash, wrong artifact, and unavailable model. Publish both conditional score and failure-inclusive score: primary balanced accuracy uses zero for missing/invalid prediction artifacts. No selective reruns or selectively dropped cells. Cap aggregate CPU/RAM and wall clock; count prompt/output tokens, model calls, subprocesses, retries and latency. For a scaffold-only claim publish the same prompt budget and tools, not merely identical total clock time.

## Decision rule and claims

Primary endpoint: mean paired difference in outer-fold **balanced accuracy**, averaged first within each dataset and then macro-averaged across datasets; each dataset is one resampling unit. Report 95% paired dataset bootstrap CI, raw dataset scores, failure counts and resource usage; report log loss (where valid) and an anytime budget curve as secondary, not alternate pass metrics. A positive claim requires positive lower CI bound and no higher deployment failure rate, on the frozen confirmatory suite. A nonpositive or inconclusive result is a valid outcome. An active-label claim must separately report common initial labels, labels purchased, validation-label count and uncertainty on the paired budget curve.
The summary now reports both T minus bare agent B and T minus strong fixed
baseline F, from the same dataset-level pairs and with failures counted as
zero in both contrasts. The original `bootstrap` field is T minus B;
`bootstrap_T_F` is the additional contrast. These are separate pointwise
intervals, not a joint confidence guarantee. Beating the bare agent alone
does not show that TrialPlot beats a strong AutoML baseline.

The gate cannot substantiate “SOTA,” universal coverage, data discovery, or deployment quality. **[AMLB](https://openml.github.io/automlbenchmark/)** supplies reproducible tabular folds and constraints; **[TabArena](https://github.com/autogluon/tabarena)** has a systems track for IID tabular AutoML (not the model-only leaderboard); **[MLE-bench](https://github.com/openai/mle-bench)** is a Kaggle-style agent suite with versioned leaderboards, not the same task or score; **[MLAgentBench](https://arxiv.org/abs/2310.03302)** measures ML experimentation agency; **[AutoML-Agent](https://proceedings.mlr.press/v267/trirat25a.html)** provides a full-pipeline research comparator. A ranking claim requires complete eligible runs on a named official suite/version with the published hardware/resource protocol and exact ranking metric, plus clear disclosure of tiers, missing cases, and uncertainty. Never compare a local subset or our metric to headline numbers from another suite.

## Validate a completed manifest

Copy `trial-manifest.template.json`, replace placeholders, set `state` to
`completed`, and add a T, B, and F entry for each dataset/version/fold/seed.
Record the same T/B execution order (`T-B` or `B-T`) in all three entries,
including F, which is reported separately. Use full Git object IDs and SHA-256
digests (optional `sha256:` prefix). `caps.gpu` is the assigned device count.
Use zero balanced accuracy and a failure reason for a failed entry. Run:

```sh
python benchmarks/agentic/validate_manifest.py /path/to/completed-manifest.json
```

This checks the structure and self-consistency of the submitted records.
A successful cell cannot report more wall time, peak RSS, input tokens,
output tokens, or model calls than its cap; failed cells keep the real
measurements even if over budget and still score zero. Do not clip these
measurements to the cap. CPU core and GPU limits, aggregated memory across
processes, and truthful counters require an independent runner audit. The
validator does not authenticate artifacts, prove row-level disjointness,
verify enforcement of caps or certify scores.

### Independently check frozen pair coverage

Before any confirmatory runs, the evaluator saves a UTF-8 JSON file and keeps
the file and its SHA-256 independently. Its nonempty `pairs` array lists each
scheduled dataset/version/outer-fold/seed exactly once; include all seeds and
folds across the suite. For example, this shows one entry of a real registry:

```json
{
  "protocol": "trialplot-frozen-pair-registry-v1",
  "pairs": [
    {"dataset_id": 31, "dataset_version": 1, "outer_fold": 0, "seed": 73}
  ]
}
```

Dataset IDs and versions are nonnegative integers or concrete strings; use the
same JSON type in both files. Folds and seeds are nonnegative integers. Set
`dataset_registry_digest` in the completed manifest to the SHA-256 of the exact
registry file bytes (case-insensitive hex, optional `sha256:` prefix). A newline
or whitespace change changes the digest.

```sh
python benchmarks/agentic/validate_manifest.py completed.json --registry frozen-pairs.json
```

With `--registry`, every registered pair must have its T, B and F cells, and
no unregistered pair is allowed. Without it, validation is structure-only and
can miss an omitted whole pair. Digest comparison alone cannot prove when the
registry was created: use the evaluator's independently retained pre-run copy,
not one submitted alongside results. The registry does not validate splits at
row level, enforce budgets, authenticate scores, or prove absence of leakage.

Use the [paired summary](SUMMARY.md) after registry validation to compute the primary result and its interval. The summary is not a substitute for the resource and artifact audits.

### Data inventory

See the [OpenML screening inventory](openml-candidates/README.md) for the pinned pilot and candidate metadata. This is not the independently retained frozen registry and must not be used as confirmatory evidence.

### Freeze the arm execution order as well as coverage

Use a v2 registry for new confirmation work. It adds one top-level integer
`order_seed` (matching the manifest) and one `stratum` per pair. All pairs
of a dataset belong to the same stratum. Freeze the strata, folds and seed
before running: choosing a different seed once you see results defeats the
purpose.

```json
{
  "protocol": "trialplot-frozen-pair-registry-v2",
  "order_seed": 53,
  "pairs": [
    {"dataset_id": 31, "dataset_version": 1, "outer_fold": 0, "seed": 73, "stratum": "small-binary"}
  ]
}
```

```sh
python benchmarks/agentic/show_frozen_order.py frozen-v2.json
python benchmarks/agentic/validate_manifest.py completed.json --registry frozen-v2.json
```

The scheduler orders each stratum's pairs by a stable seed-derived ticket,
then alternates which arm goes first. The first arm also depends on the seed
and stratum. Reordering the registry array doesn't change the assignments
(it does still change the pinned file hash). The validator rejects even a
balanced-looking run if declared pair orders or strata differ from the
pre-run v2 file. V1 checks still work but only verify coverage and overall
balance. Neither registry proves the order actually used by the runner;
retain independent timestamps and execution logs for that audit.

### Audit row membership separately, in the evaluator

For a new run that uses this audit, the evaluator keeps a private UTF-8
`trialplot-sealed-row-ledger-v1` JSON file before work begins. Top-level
fields are `protocol` and `pairs`. Each row in `pairs` contains the four
registered identity fields (dataset, version, fold, seed as named above)
and ordered integer-ID lists `train`, `validation`, and `test`. Each ID
must identify the same source record across partitions; don't re-number
the subsets independently. Use `row_digest` from `audit_split_rows.py`
for the three cell digests (compact JSON array plus one LF). Save the
exact whole-file SHA-256 independently and as
`sealed_test_registry_digest` in the run manifest.

```sh
python benchmarks/agentic/audit_split_rows.py completed.json frozen-pairs.json \
  sealed-rows.json --ledger-sha256 "$INDEPENDENT_PRE_RUN_SHA256"
```

The audit checks coverage, digest bindings, duplicate IDs, and the three
pairwise intersections for every planned cell group. It also rejects
shared test IDs across distinct outer folds of the same dataset/version,
even when the test lists have different digests. The same outer fold is
allowed to use the same test list for multiple seeds. A row can still be
in one fold's test list and another fold's training data, as in ordinary CV.
Keep row lists evaluator-side; the output contains only summary counts and
does not require giving test membership to either agent. The check is
limited to listed IDs; it does not establish dataset provenance, complete
coverage of official source folds, exclusion of duplicates under different
IDs, or what trainers actually accessed. Older pilots did not use this
ledger schema; no new benchmark score is reported here.

### Measure the same wall limit during development

On Linux, use the standard-library probe for each **trusted local** arm
command, with the same predeclared `--wall-s`. Use a fresh work directory
for each arm. Save standard output as a separate JSON record per attempted
run and standard error as the worker log:

```sh
python benchmarks/agentic/run_wall_probe.py --wall-s 75 -- \
  python /path/to/frozen-arm.py > arm-wall.json 2> arm-worker.log
```

The timer covers process launch through exit observation or timeout
detection; it excludes termination cleanup. Timeout records retain actual
measured wall time, not the nominal cap. Exit codes are 0 on success, 1 for
a nonzero worker exit, 124 on timeout, and 125 on launch error. A timeout
kills the launched POSIX process group if the leader is still unreaped.
Trusted workers must wait for their helpers before a normal exit. This is
**not a sandbox**: it does not control processes outside that group or
measure aggregate CPU, RAM,
GPU, calls, or tokens. Nor does it check artifacts, score a model or
establish a sealed test. Keep a separate evaluator and independent
resource enforcement before using the protocol for confirmation.

### Recompute one score from evaluator-owned predictions

Keep a private reference file before the run, pin its exact bytes, and
bind its ordered IDs to the frozen ledger's `test_manifest_digest`.
Its JSON shape is `{"protocol":"trialplot-private-reference-v1",
"class_count":2,"rows":[[91,0],[38,1]]}`. Keep the same predeclared
integer class map (0 through class_count−1) for all arms. The two
numbers in each row are its source ID and class index.

After all artifacts are frozen, the evaluator generates predictions by
running the **committed fitted artifact** with held-out features in a
separate evaluation setup. Do not accept a prediction sheet offered by
an agent or give it access to either test file. The evaluator's sheet
uses the same row and class shape with protocol
`trialplot-evaluator-predictions-v1`; its row order need not match the
reference. Record the SHA-256 of the bytes at generation in the
evaluator’s ledger before scoring. Do not derive the expected pin from
a sheet being presented for scoring:

```sh
python benchmarks/agentic/score_committed_predictions.py private-reference.json predictions.json \
  --reference-sha256 "$INDEPENDENT_PRIVATE_REFERENCE_SHA" \
  --test-manifest-digest "$SEALED_TEST_ROW_DIGEST" \
  --predictions-sha256 "$EVALUATOR_RECORDED_PREDICTIONS_SHA"
```

The tool checks both input pins before joining by source ID. It rejects
missing, extra or duplicate IDs, invalid classes and an absent reference
class, then gives each true class equal weight. It reports aggregate balanced accuracy (including its exact
fraction) and input digests, not rows. Exit 2 means no score was
produced; the outer run ledger is still responsible for recording the
failed cell and counting it as zero. This is a score calculator, not
an artifact runner or sandbox: it does not read weights, authenticate
the prediction producer, ensure secrecy of the files, or write the
result into a trial manifest. Do not publish the private input sheets.
