# Task 3 development replay with separate file views

This extends the [staged development replay](OPENML-TASK3-PILOT.md) using
the same pinned public inputs, fold 0, seed 43, and fixed ExtraTrees model.
It tests whether the runner can stage an evaluation without mounting the
reference alongside the trainer. It is **not** a new score comparison.

| Process | Task files visible inside its mount view |
| --- | --- |
| Fit | Inner training rows and labels, writable empty artifact directory |
| Predict | Read-only fitted artifact and unlabeled outer-fold rows |
| Trusted parent/evaluator | Original inputs, held-out answers, predictions |

Both child processes receive explicitly mounted runtime and source files
plus their phase inputs and standard system or scratch mounts. Before running the trusted script they each try
opening the original data, split and answer files by their real paths, along
with the other phase's input by its real path. All eight attempts must report
that the path is absent or the replay aborts.
A positive control that deliberately checked a mounted input was rejected
before creating an artifact. Failure to start bubblewrap
does not trigger a plain-process retry. Prediction verifies the model bytes
before loading; the evaluator hashes the prediction stream before scoring.

    python benchmarks/agentic/task3_mount_replay.py --runtime "$PYTHON_RUNTIME" chess.arff splits.arff

Use a dedicated relocatable Python installation with scikit-learn 1.8.0 and
dependencies ($PYTHON_RUNTIME contains bin/python), not a directory containing
source data. This was run on x86-64 Linux with Python 3.12.16; bubblewrap is
required at /usr/bin/bwrap. Input checksums and provenance are in the pilot.

Two fresh replays produced identical output: all 320 examples, balanced
accuracy 50615/51102 (99.0470%). Model and prediction SHA-256 matched the
prior plain-process replay exactly. This only establishes that the file-view
split worked for these inputs and this trusted trainer on this machine.

The host would not permit creating a network-isolated loopback with
bubblewrap. This replay makes **no network-isolation claim**, runs no agent
or untrusted artifact, does not hide public ground truth, and does not
establish the isolation required for confirmation. In particular, do not
load an agent-provided pickle or run arbitrary proposed training code here.
