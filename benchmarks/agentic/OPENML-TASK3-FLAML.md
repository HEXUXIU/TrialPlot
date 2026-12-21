# Fixed non-agent AutoML check on development task 3

This is a **development run**, not a confirmatory F arm. It uses the same
pinned OpenML chess data, official repeat 0/fold 0 and stratified inner
split (seed 43) as the [two fixed model controls](OPENML-TASK3-PILOT.md):
2,300 fit, 576 validation and 320 test rows. No new dataset or agent was
evaluated.

A restricted [FLAML](https://microsoft.github.io/FLAML/docs/Use-Cases/Task-Oriented-AutoML/)
preset searches LightGBM, XGBoost, Random Forest and Extra Trees for 20
logged trials, using validation balanced accuracy, one configured thread,
and no search subsampling, ensemble or final refit. The encoder is fit on
inner fit rows only. The selected pipeline is serialized and hash-verified
before parsing the outer test rows; the reloaded validation score must
match the selected score. No agent gets test rows. The process is not an
isolated evaluator and does not provide a general access or resource
guarantee.

| Development control | Validation balanced accuracy | Test balanced accuracy |
|---|---:|---:|
| FLAML, selected XGBoost | 97.2166% | 98.7476% |
| Earlier fixed Extra Trees | 99.1066% | 99.0470% |

The preset did **not** beat the previously run fixed model on this fold;
keep both controls rather than declaring the 20-trial preset stronger.
The controls used different fit counts; this is not a matched-compute
comparison. Three same-seed runs gave the same trial records, selected
model digest and scores. FLAML search took 0.316–0.336 s in these runs,
excluding import, preprocessing, export and test; do not compare it with
the earlier end-to-end wall time. This is not multi-seed evidence, a
leaderboard result or a claim about other FLAML presets.

## Reproduce

Use the official task files from the [development payload audit](openml-candidates/README.md#verify-the-cached-metadata-offline).
Run in a separate environment; the main package does not depend on FLAML.

```sh
python -m pip install 'FLAML==2.3.6' 'xgboost-cpu==2.1.4' 'lightgbm==4.6.0' \
  'numpy==2.3.5' 'scipy==1.17.0' 'scikit-learn==1.8.0' 'joblib==1.5.3' 'pandas==2.2.3'
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 timeout 75s \
  python benchmarks/agentic/openml_task3_flaml.py kr-vs-kp.arff Task_3_splits.arff
```

[Aggregate run record and trial ledger](openml-task3-flaml.results.json).
The environment was Python 3.12 on Linux x86‑64. The container did not
enforce a measured RAM/CPU cap; the outer timeout is for this command,
not paired budget enforcement. A formal comparison still needs a frozen
preset, common caps and multiple sealed datasets.
