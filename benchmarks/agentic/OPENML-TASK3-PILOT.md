# OpenML task 3: development-only split pilot

Source: Alen Shapiro (1983), [Chess (King-Rook vs. King-Pawn)](https://doi.org/10.24432/C5DK5C), UCI Machine Learning Repository, [CC BY 4.0](https://archive.ics.uci.edu/dataset/22/chess%2Bking%2Brook%2Bvs%2Bking%2Bpawn). We used the [OpenML task 3](https://www.openml.org/t/3) mirror and official splits, with no dataset payload redistributed.

```sh
curl -fL https://www.openml.org/data/v1/download/3/kr-vs-kp.arff -o kr-vs-kp.arff
curl -fL https://www.openml.org/api_splits/get/3/Task_3_splits.arff -o Task_3_splits.arff
OPENBLAS_NUM_THREADS=1 python benchmarks/agentic/openml_task3_pilot.py kr-vs-kp.arff Task_3_splits.arff
```

Pinned SHA-256 checks precede use of either file. Official repeat 0, fold 0;
stratified 20% inner validation, seed 43. Within the fold: 2,300 fit, 576
validation, and 320 held-out test rows. Both fixed learners share the same
train-only one-hot pipeline, with unknown categories ignored. Inner balanced
accuracy selected ExtraTrees. The script reads the whole file for its hash,
but parses only outer-training examples in the fitting stage; both models
are serialized and hashed before any test examples are parsed. This avoids
test-based selection in the supplied script, not an OS-level split of trust.

| Fixed control | Inner balanced accuracy | Official fold test BA |
|---|---:|---:|
| Logistic regression | 96.47% | 95.48% |
| ExtraTrees (80 trees) | 99.11% | 99.05% |

One CPU thread; scikit-learn 1.8.0, NumPy 2.3.5, joblib 1.5.3. Local pilot
wall time 0.868 s (not interpreter startup); fit/validation/export took
0.078 s and 0.650 s for the two controls, respectively. See the aggregate
JSON for exact metrics. Timing is descriptive and machine-dependent.

This is one predeclared development fold and its scores are now public
development evidence, not untouched confirmatory evidence. No LLM agent,
active annotation simulation, official leaderboard comparison, or SOTA
claim is made. The committed model hashes record local stage ordering; they
are not expected to be portable across dependency versions.

A separate [bounded FLAML development check](OPENML-TASK3-FLAML.md) used this
same split. Its 20-trial preset did not beat the fixed Extra Trees control.

### Staged Extra Trees replay

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  python benchmarks/agentic/task3_staged_replay.py kr-vs-kp.arff Task_3_splits.arff
```

On the same development fold and inner seed 43, the launcher supplied
only the 2,300 fit rows to a trusted subprocess. The saved one-hot plus
Extra Trees pipeline was hashed. A second subprocess verified the exact
model bytes before predicting on 320 unlabeled outer-test examples.
The replay records the prediction digest from the predictor’s output
before writing the sheet. A third process checks that digest and the
pinned reference before recomputing balanced accuracy: **50,615/51,102 ≈ 99.0470%**, matching the
earlier fixed-model score. The replay does not repeat validation model
selection; it deliberately replays that one known preset.

Preparation reads the public source and separates files; the trainer
and predictor receive no reference argument. All subprocesses run under
the same account with a shared working directory, so separate steps
are **not actual access isolation**. This runner only loads the trusted
pickle it just created. Never pass an externally supplied model to it.
This is not a new holdout, matched compute comparison or SOTA result.

For a separate mount-view control on this same fold, see the
[development replay with separate file views](TASK3-MOUNT-REPLAY.md).
