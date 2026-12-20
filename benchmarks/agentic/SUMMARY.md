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
over every task. The output includes exact run failure counts. It does not
certify that a registry was frozen in advance, determine a pass, or produce
a leaderboard rank. Resource and secondary metric audits remain separate.
