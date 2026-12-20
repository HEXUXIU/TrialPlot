# Paired offline CLI benchmark

Run from the benchmark directory: `python cli_paired_control.py ../..` when this directory is `benchmarks/active-learning`, or pass the actual project directory. Install that checkout's `pyproject.toml` dependencies. Use `python cli_paired_control.py /path/to/frozen-checkout > cli_paired_control.jsonl` to record a different release. No network, model provider, or GPU. A fresh subprocess exercises the CLI each time, using only a goal string to resolve the built-in catalog dataset, with a fixed ExtraTrees learner.

Two tasks, five split seeds each (17, 23, 41, 53, 67), three acquisition policies, 30 runs. The test checks the initial training ids, validation ids, and held-out test ids are identical between policies in each seed, and all splits are disjoint. The model must be exported successfully and the release's training kernel checks test prediction round-trip during serialization. Fit selects from training and fixed validation only, never the held-out test. The fixed validation labels shown below are additional to the acquired training labels. The initial training seed is class-aware in this labeled-pool simulation; this is not an unlabeled cold start or a human annotation experiment. Numbers across datasets/splits are descriptive, not proof of general improvement.

| Dataset | Acquired training labels | Additional validation labels | Random mean bal. acc. | Entropy | Critic |
|---|---:|---:|---:|---:|---:|
| Digits | 200 | 360 | 93.52% | 94.53% | 94.60% |
| Wine | 75 | 36 | 98.97% | 97.46% | 98.49% |

Critic improved on random in 5/5 digits splits (paired changes +0.03 to +2.54 pp), but did not win on wine on average. A frozen rerun reproduced all test quality metrics exactly. Wall-clock time includes fresh Python interpreter/model dependency startup, local data, fit, export, and reload, not model-provider or human labeling time. These task scores do not claim improvement on the MLE-bench / MAAB benchmark or application of a live LLM planner. Per-run logs include source hashes, exact label choices, validation history, test metrics, and wall time; no training artifacts or external data are shipped.

`legacy_replication.json` independently checks the original five-seed v0.2 ExtraTrees digits run and confirms its historical results, but is not directly comparable to the CLI replay: a different split setup, sample acquisition schedule, ensemble configuration, and score definition.


## Exploratory control: breast_cancer at 60 acquired labels

This scikit-learn dataset already appeared in the logistic-regression control
at other budgets. This run changes the budget and estimator on a previously
seen dataset; it is not independent cross-dataset confirmation.

```sh
python benchmarks/active-learning/cli_paired_control.py . --cancer60 > cancer60.jsonl
```

Run from the repository root. The recorded benchmark used source
`5b4893fba19aa47e304dbd0611b8eba30861f861`, scikit-learn 1.8.0 and NumPy
2.3.5. Fixed single-thread 80-tree ExtraTrees, 10 class-aware initial acquired
labels then batches of 10, six fits per arm. Each arm uses 60 training labels
and has the same 114 validation labels available (174 visible in total); 114
held-out rows are scored after training. All three arms within each seed have
matching initial, validation and test IDs; acquisition, validation and test
IDs are disjoint within each arm.

| Seed | Random balanced acc. | Entropy balanced acc. | Critic balanced acc. |
|---|---:|---:|---:|
| 101 | 96.43% | 96.92% | 96.92% |
| 102 | 92.66% | 94.54% | 95.24% |
| 103 | 91.96% | 91.96% | 94.35% |
| 104 | 89.68% | 96.73% | 95.34% |
| 105 | 95.73% | 95.24% | 94.05% |
| Mean | 93.29% | 95.08% | 95.18% |

Critic vs random: +1.88 percentage points (4/5 better); critic vs entropy:
+0.10 points (2 better, 1 tie, 2 worse). Medians for CLI wall time were
2.084/2.057/1.995 seconds in random/entropy/critic order; the complete run took
31.385 seconds. Timings include startup and model export; fixed execution
order and machine noise prevent a latency ranking. [Full paired results](cli_paired_control.cancer60.jsonl). A separate replay
reproduced all 15 acquisition sequences, scores, and non-timing records.

The five test holdouts overlap. These differences are descriptive, not
independent replications or evidence of advantage over entropy, leaderboard
SOTA, medical utility, or diagnostic performance. This is an offline
acquisition-policy comparison, not an LLM-agent comparison.
