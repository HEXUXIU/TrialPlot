# Two development splits without exact-input overlap

The original [Letter](OPENML-LETTER-AUDIT.md) and [MAGIC](OPENML-MAGIC-AUDIT.md)
splits mix some identical inputs between train and test. This development
alternative keeps every record, assigns all exact numeric matches to the
same fold, and places larger groups first to balance class counts.
MAGIC's row ID is excluded before grouping. Contradictory labels within
any group are rejected rather than silently resolved.

- **Letter:** 20,000 records, 18,668 distinct vectors. Three evaluation
  folds of 6,667 / 6,667 / 6,666; each class differs by at most one
  record between folds.
- **MAGIC:** 19,020 records, 18,905 distinct vectors. Three evaluation
  folds of 6,340; each class differs by at most one record between folds.

Every row is an evaluation row exactly once and its exact vector is
absent from that fold's training complement. These are *new development
splits*, not replacements for official benchmark scores. This checks
exact numeric equality only, not near-duplicates, fonts, instruments or
shared provenance. It does not make either previously examined dataset
an independent confirmatory dataset. No learner was trained or scored.

To reproduce, use the OpenML ARFF files pinned in the audits:

```sh
python benchmarks/agentic/exact_vector_dev_folds.py letter letter.arff
python benchmarks/agentic/exact_vector_dev_folds.py magic magic.arff
```

The JSON outputs pin each data payload and the sorted, zero-based
evaluation indices of each fold. Two independent processes with different
hash seeds (one with Python assertions disabled) produced identical JSON.

## A fixed learning-curve control

On those exact three folds, keep the first record for each distinct vector
in fitting and evaluation. Thus repeated records neither buy training
labels nor get extra evaluation votes. Fit scaled 5-nearest-neighbors
and 80 Extra Trees on the **same** 400 or 1,600 labeled vectors per fold.
The small set is a subset of the large one. For each class, draw from
one seeded permutation of its training vectors, with equal class
quotas apart from rounding. The generator uses known labels to select
the inputs, so this is an **already labeled pool** comparison, not a
simulation of how many labels it costs to discover rare examples.
Scaling is fitted only on the selected training vectors. No selection,
threshold tuning or score-driven retries.

Mean balanced accuracy across the three development folds:

| Dataset | Labeled vectors | Scaled 5-NN | Extra Trees |
| --- | ---: | ---: | ---: |
| Letter | 400 | 52.14% | 72.29% |
| Letter | 1,600 | 74.75% | 86.17% |
| MAGIC | 400 | 75.43% | 81.15% |
| MAGIC | 1,600 | 77.93% | 83.34% |

Extra Trees led on every tested fold/budget pair. More labels bought much
more on Letter than MAGIC here; for Extra Trees the gains were 13.88 and
2.19 percentage points, respectively. Keep the cheap fixed baseline for
a future matched comparison rather than crediting a planner for a gain
over 5-NN. The folds are development data, not sealed test data, and the
twelve pairs are not twelve independent datasets. No generalization
to unseen fonts or telescope conditions follows.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python benchmarks/agentic/exact_vector_learning_curves.py letter letter.arff
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python benchmarks/agentic/exact_vector_learning_curves.py magic magic.arff
```

[Letter records](letter-exact-vector-control.json) and
[MAGIC records](magic-exact-vector-control.json) include fold, seed,
labeled-vector index digest, denominators and scores. Both outputs
matched in two fresh processes with NumPy 2.3.5 and scikit-learn 1.8.0.

## When training labels must be requested

The preceding control uses known class quotas. This separate paired
development test starts from the same **100 uniformly sampled labels** in
each arm and spends **400 total**, counting the initial batch. At each
remaining round, keep the same fixed 80 Extra Trees and acquire 100
previously unseen vectors, either in random order or by prediction
entropy. Each arm does four fits. No validation labels are used. The
acquisition function receives unlabeled predictors and an oracle that
reveals only the selected labels; the test complement is not passed in.
Ties in entropy use the same initial seeded random permutation.

Mean balanced accuracy over three folds × two paired seeds:

| Dataset | Random | Entropy | Entropy minus random |
| --- | ---: | ---: | ---: |
| Letter | 71.20% | 62.03% | −9.17 pp |
| MAGIC | 79.37% | 81.12% | +1.75 pp |

Entropy lost all six Letter pairs (−12.60 to −6.86 pp) and won all six
MAGIC pairs (+1.12 to +2.53 pp). Keep a random baseline rather than
assuming uncertain examples are always better. A dataset-dependent
policy or a coverage safeguard would need fresh validation; this
comparison does not identify why the results differ. Splits were
prepared using the public class labels; the acquisition code does not
use unseen ones to select examples. Six pairs per dataset are not six
independent datasets. This is neither a held-out ranking nor a product
default change.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python benchmarks/agentic/exact_vector_acquisition.py letter letter.arff
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python benchmarks/agentic/exact_vector_acquisition.py magic magic.arff
```

[Letter ledger](letter-exact-vector-acquisition.json) and
[MAGIC ledger](magic-exact-vector-acquisition.json): counts and batch
digests, final prediction digests and scores. Both records replayed
byte-for-byte in separate processes under the same package versions.

## Reserve half the requests for exploration

This follow-up reuses the same six development pairs and adds a third
arm. Start all three with the same 100 labeled examples. On each
subsequent round, take the first 50 remaining vectors in the seeded
random order, then the 50 most uncertain of the rest. This is a fixed
exploration ratio chosen for this probe, not fitted on outcomes or a
geometric diversity guarantee. The reserved prefix is not a fresh
independent draw at each round. The label budget, model recipe, number
of fits and test vectors are unchanged. The two original arms reproduce
their prior records exactly.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python benchmarks/agentic/exact_vector_acquisition.py letter letter.arff --half-random
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python benchmarks/agentic/exact_vector_acquisition.py magic magic.arff --half-random
```

| Dataset | Half random | vs random | vs entropy |
| --- | ---: | ---: | ---: |
| Letter | 69.96% | −1.24 pp (2/6 wins) | +7.92 pp (6/6 wins) |
| MAGIC | 80.75% | +1.39 pp (6/6 wins) | −0.36 pp (2/6 wins) |

The mixed rule falls between its two controls on both dataset means:
it recovers most of entropy's loss on Letter and retains most of
entropy's gain on MAGIC, but does not beat the better control on either
mean. This is a tradeoff on reused development folds, not proof that
the tradeoff will hold on new problems. Keep the product default and
test on fresh datasets before adopting a selection policy.

[Letter ledger](letter-exact-vector-half-random.json) and
[MAGIC ledger](magic-exact-vector-half-random.json) match byte-for-byte
across two runs each.
