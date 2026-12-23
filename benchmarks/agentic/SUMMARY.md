# Reduce a completed paired benchmark

```sh
python benchmarks/agentic/summarize_manifest.py completed.json --registry frozen-pairs.json
```

The command validates the completed manifest against the evaluator's frozen
pair registry before scoring. It averages seeds within each outer fold,
then gives folds equal weight within each dataset and datasets equal weight
across the suite. The primary effect is the mean of dataset-level T − B
differences. F is reported separately. Failed runs contribute zero to primary
scores. The secondary success-only scores condition each arm separately,
so differences between them are not paired evidence.

The 95% percentile bootstrap resamples paired dataset differences 10,000
times (seed 88441, at most 256 datasets). It represents sensitivity to which
datasets are in this suite, not independent replicate runs or confidence
over every task. The output includes exact run failure counts and dataset-level
failure rates averaged across seeds, then folds. `macro_failure_rates` gives
each dataset equal weight; the signed `failure_rate_delta_T_B` and
`failure_rate_delta_T_F` are positive when TrialPlot failed more often.
A dataset with extra seeds does not get extra weight. For example, if one
dataset has nine successful seeds on one fold and one failure on a second
fold, and a second dataset has only one successful run, the raw failure
count is 1/11 but the equal-dataset rate is 25%. These are descriptive
rates, not an automatic pass or deployment guarantee. The summary does not
certify that a registry was frozen in advance, determine a pass, or produce
a leaderboard rank. Resource and secondary metric audits remain separate.

The `paired_completion_counts` blocks join each run by dataset, version,
fold and seed. A four-way tally is shown for T versus B and T versus F,
overall and per dataset: both completed, T alone completed, comparator
alone completed, or neither completed. Equal failure rates can hide
different failed pairs. These are raw paired run counts (not
dataset-weighted rates) and do not say whether any successful result was
better. They never remove failures from the primary score.

The leave-one-dataset-out diagnostic repeats the equal-weight mean after
each single omission, using the same failure-inclusive scores. Inspect the
range and individual omissions to see whether one dataset supports the
apparent gain. With only one dataset the range is null. This is not a
confidence interval, a second success criterion, or permission to report
a more favorable subset; the frozen complete-suite score remains primary.

For a new run with a private evaluator row ledger, pass both ledger
arguments to withhold the summary if any row-membership check fails:

```sh
python benchmarks/agentic/summarize_manifest.py completed.json --registry frozen-pairs.json \
  --ledger sealed-rows.json --ledger-sha256 "$INDEPENDENT_PRE_RUN_SHA256"
```

The JSON distinguishes `registry_and_row_membership` from
`registry_coverage` and reports check counts, not row IDs. The digest
must come from the evaluator’s independent pre-run record, not be
recomputed from the file during review. This check does not recompute
scores or establish which rows were actually used.

For a confirmatory run, also check an evaluator-held admission roster:
add `--family-roster admitted.json --family-roster-sha256 "$FROZEN_ROSTER_SHA256"`.
The JSON uses protocol `trialplot-family-roster-v1` and a `datasets` list
of `dataset_id`, `dataset_version`, `family` and `role`. Use one canonical
lowercase family identifier per source family and the role `confirmatory`.
A development entry, two datasets from the same declared family, or missing
or extra dataset versions withholds the summary. Leave this option off for
development and structural checks. The digest comes from a separate
pre-run record. This checks the recorded admission decisions, not whether
the manually assigned families really are independent or have never been
seen by the model. A checked roster is not an evaluation result.

To make these checks mandatory for a particular invocation, use:

```sh
python benchmarks/agentic/summarize_manifest.py completed.json \
  --require-frozen-evidence --registry frozen-pairs.json --registry-sha256 "$FROZEN_PAIRS_SHA256" \
  --ledger sealed-rows.json --ledger-sha256 "$FROZEN_ROWS_SHA256" \
  --family-roster admitted.json --family-roster-sha256 "$FROZEN_ROSTER_SHA256"
```

This mode requires a v2 pair registry with planned execution order and
independent pre-run pins for all three evidence files. No score is output
if any required check fails. A successful report marks
`frozen_evidence_records_checked`; that field does not attest that the
evaluator held the files privately, that the pins were created before
training, or that the reported scores were computed correctly.
