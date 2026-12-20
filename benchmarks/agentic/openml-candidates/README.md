# OpenML candidate inventory (not a frozen confirmatory suite)

Source: [original AMLB classification task collection 218](https://www.openml.org/search?id=218&study_type=task&type=study). The [later AMLB classification suite](https://docs.openml.org/benchmark/automl/benchmark_on_openml/) is 271; this inventory does not represent that suite or an official leaderboard run.

The screen was defined without performance: human-readable sourced public supervised classification targets; original 10-fold OpenML CV; no clinical, credit, hiring, surveillance, personally identifying or demographic classification; hold related versions/families together; prefer low-compute tabular inputs. This is a screened convenience inventory, not a claim to include all eligible tasks. Development tasks (car and kr-vs-kp) are separate from all 8 candidates by pinned task, dataset, and declared family. Dataset versions in the inventory are not substitutes for verifying lineage and duplicate rows against other datasets.

Before a task becomes eligible: verify source license beyond vague OpenML “Public” labels, inspect documentation for clustering/entity/time dependence (software defects, image segments and vehicle silhouettes especially), verify exact dataset and official fold payloads, record dataset and splits SHA-256, remove or group disallowed dependencies before declaring eligibility, and qualify missing/nominal-feature support. Freeze decisions before scores; do not silently replace unavailable arms. The 8 candidate tasks are fewer than the benchmark gate's 12 confirmatory datasets. No confirmatory manifest or SOTA result exists.

## Verify the cached metadata offline

Get the exact metadata objects into one directory:
- `suite218.json`: `https://www.openml.org/api/v1/json/study/218`
- `task-<task_id>.json`: `https://www.openml.org/api/v1/json/task/<task_id>`
- `data-<dataset_id>.json`: `https://www.openml.org/api/v1/json/data/<dataset_id>`

Then run `python check_candidate_suite.py openml-candidate-suite.json CACHE_DIR`.
The checker makes no network requests. Result with cached official metadata:
**10/10 records matched**, including suite membership, role nonoverlap, data
version/target, and official 10-fold procedure. A metadata declaration is not
verification of downloaded data. All four initial ARFF transfers (datasets 3
and 40975 and their task split files) timed out after ~18 seconds with zero
bytes received in this environment, although the JSON APIs worked. A follow-up using the same OpenML paths with the `www.openml.org` host retrieved both files for **development task 3**. The development dataset matched its declared MD5. Its 3,196 records have distinct predictor rows; all 10 official folds had complete, nonoverlapping train/test roles and each row was in test exactly once. No model was run. The other development task and all eight candidate payloads remain unverified here.

| Development payload | Bytes | SHA-256 |
| --- | ---: | --- |
| [Task 3 dataset](https://www.openml.org/data/v1/download/3/kr-vs-kp.arff) | 489,987 | `b22a8a12bd40648400b000bad0545683b8ecd33ac84f2c265dd5c309c832fd69` |
| [Task 3 split](https://www.openml.org/api_splits/get/3/Task_3_splits.arff) | 465,241 | `a0886aee707c3c319627ab4a66be5bf88bb126c4a606dd19a8f67eb96636cd47` |

The `rowid` field is zero-based for this exact file and split pair. Do not infer license clearance, eligibility or row order for another representation from these checks.

[First development-fold smoke test](../OPENML-TASK3-PILOT.md): run two fixed controls and replay scoring without touching the confirmatory candidates.
