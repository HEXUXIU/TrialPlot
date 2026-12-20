# Paired offline CLI benchmark

Run from the benchmark directory: `python cli_paired_control.py ../..` when this directory is `benchmarks/active-learning`, or pass the actual project directory. Install that checkout's `pyproject.toml` dependencies. Use `python cli_paired_control.py /path/to/frozen-checkout > cli_paired_control.jsonl` to record a different release. No network, model provider, or GPU. A fresh subprocess exercises the CLI each time, using only a goal string to resolve the built-in catalog dataset, with a fixed ExtraTrees learner.

Two tasks, five split seeds each (17, 23, 41, 53, 67), three acquisition policies, 30 runs. The test checks the initial training ids, validation ids, and held-out test ids are identical between policies in each seed, and all splits are disjoint. The model must be exported successfully and the release's training kernel checks test prediction round-trip during serialization. Fit selects from training and fixed validation only, never the held-out test. The fixed validation labels shown below are additional to the acquired training labels. The initial training seed is class-aware in this labeled-pool simulation; this is not an unlabeled cold start or a human annotation experiment. Numbers across datasets/splits are descriptive, not proof of general improvement.

| Dataset | Acquired training labels | Additional validation labels | Random mean bal. acc. | Entropy | Critic |
|---|---:|---:|---:|---:|---:|
| Digits | 200 | 360 | 93.52% | 94.53% | 94.60% |
| Wine | 75 | 36 | 98.97% | 97.46% | 98.49% |

Critic improved on random in 5/5 digits splits (paired changes +0.03 to +2.54 pp), but did not win on wine on average. A frozen rerun reproduced all test quality metrics exactly. Wall-clock time includes fresh Python interpreter/model dependency startup, local data, fit, export, and reload, not model-provider or human labeling time. These task scores do not claim improvement on the MLE-bench / MAAB benchmark or application of a live LLM planner. Per-run logs include source hashes, exact label choices, validation history, test metrics, and wall time; no training artifacts or external data are shipped.

`legacy_replication.json` independently checks the original five-seed v0.2 ExtraTrees digits run and confirms its historical results, but is not directly comparable to the CLI replay: a different split setup, sample acquisition schedule, ensemble configuration, and score definition.

