# When an empty cell means something different elsewhere

This is an invented stress test, not training on APSFailure. The
[APS audit](OPENML-APS-AUDIT.md) showed why dropping incomplete records
would change that dataset. This probe tests a separate idea: keeping all
rows is not enough if missingness reflects a workflow that changes.

Two independent normal measurements, plus noise, determine a binary
answer. The first measurement is always observed. For the second,
the training shop leaves it blank 75% of the time for positives and
10% for negatives. Held-out shops follow the same rule, a rule unrelated
to the answer (42.5% for both), or the reversed rule. The held-out
examples and random numbers are the same across the three rules; only
which measurements are hidden changes. This dependency is deliberately
strong and is not meant as a realistic missingness estimate.

All four policies used the same histogram-gradient-boosted tree family
and hyperparameters. Per seed, 1,600 training and 2,400 held-out
examples; 20 paired seeds. Medians were fitted only on the training
samples. No selection was done on held-out outcomes. Implemented as
a development probe; not a product default, a claim for real datasets,
or evidence that TrialPlot beats another agent.

## Mean balanced accuracy

| Policy | Same rule | Neutral rule | Reversed rule |
| --- | ---: | ---: | ---: |
| Training median | 86.39% | 67.81% | 48.93% |
| Training median + missing flag | 86.43% | 67.48% | 48.14% |
| Native missing-value handling | 86.41% | 67.45% | 48.24% |
| Omit that measurement | 75.10% | 75.10% | 75.10% |

The same-shop result favors keeping the measurement, but its advantage
does not transfer. A tree can learn that the filled median itself
marks many blanks, so not providing a flag does not remove that signal.
Omitting the measurement removes both its value and the blank pattern.
This is a diagnostic control, not a recommendation to discard real
features. In a real problem, decide what generalization matters, ask
how measurements were collected, and check an appropriately separate
batch before making a transfer claim.

Run twice with scikit-learn 1.8.0, single-threaded:

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python benchmarks/agentic/missingness_shift_probe.py > results.json
```

The 240 score records reproduced byte-for-byte in this environment
(SHA-256 `6aef65fca24653f20360310eaf97709faa1cc348152a7a877b08dab97982c7e1`).
