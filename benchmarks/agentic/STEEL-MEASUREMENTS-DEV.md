# Steel Plates: development controls with only the 27 measurements

The [Steel audit](OPENML-STEEL-AUDIT.md) shows that the six released outcome
columns give away the binary target. This replay excludes them, accepts
only the pinned official fold-0 **training** export, and never loads the
original ARFF or official test rows. The goal remains the mirror's binary
common-versus-other fault distinction, not prediction among seven classes.

Each of three fixed seeds (43–45) makes a stratified 80/20 inner split of
the same 1,746 official training examples: 1,396 available to fit, 350
for development validation. Within a seed, both methods get the same
nested random prefixes of 60, 240 and 1,396 labels. Scaling for logistic
regression is fitted only on the prefix; the other control is a fixed
80-tree ExtraTrees model. There is no hyperparameter sweep or agent.
No independent production run, plate group or official test fold was scored.

| Training labels | Logistic balanced accuracy | ExtraTrees balanced accuracy |
| ---: | ---: | ---: |
| 60 | 60.92% | 62.92% |
| 240 | 63.63% | 71.91% |
| 1,396 | 65.87% | 80.36% |

The constant-class control would score exactly 50% because both classes
are present. The results suggest the measurements carry a useful signal
in this development partition. These are repeated inner splits of one
training fold, not independent evaluations; none of these numbers is the
official task score or evidence of SOTA. This does not change eligibility
or validate transfer to new plates.

After generating the training-only CSV from the audit's pinned files:

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python benchmarks/agentic/steel_measurements_dev.py train-only.csv
```

All [18 result records](steel-measurements-dev.json) reproduced
byte-for-byte with scikit-learn 1.8.0 on single-threaded CPU.

## Matched label acquisition

On the same three inner partitions, a second probe held the ExtraTrees
fit and label budget fixed. Each method started on the same seed-specific
30 rows. Later batches of 30 used either seeded random order, highest
prediction entropy, or 15 random followed by the 15 highest-entropy
remaining rows. A separate acquisition permutation was used in this probe;
compare across its arms, not to the prefixes in the table above. Proposed
labels were revealed only after picking each batch. Validation was outside
the acquisition pool; no identical measurement vectors crossed that split.

| Acquired labels | Random | Entropy | Half random |
| ---: | ---: | ---: | ---: |
| 60 | 62.53% | 66.42% | 66.52% |
| 240 | 72.33% | 72.07% | 72.93% |

These are means of balanced accuracy, giving the two fault categories equal
weight. Both adaptive methods beat random on all three inner splits at 60
labels, but only on one of three each at 240 (different splits). This is
evidence to investigate tiny-label budgets, not support for a new default.
The 18 [decision records](steel-acquisition-dev.json), including batch
fingerprints and confusion counts (label 2 positive), matched byte for
byte on independent single-thread CPU runs with scikit-learn 1.8.0.
The official test and new production runs were not evaluated.

```sh
python benchmarks/agentic/steel_acquisition_dev.py train-only.csv
```

### What the early gain trades away

The same 18 records count false negatives (misses of **label 2**) and
false positives (label 2 flagged on a label 1 example). Each budget/policy
combination counts 363 positives and 687 negatives across the three
validation splits. Examples can recur across splits: these are aggregated
validation decisions, not 1,050 independent parts.

| Labels | Random: misses / false alarms | Entropy | Half random |
| ---: | ---: | ---: | ---: |
| 60 | 244 / 53 | 182 / 117 | 204 / 74 |
| 240 | 166 / 66 | 160 / 81 | 159 / 71 |

At 60 labels, entropy missed 62 fewer cases than random but added 64 false
alarms. If a false alarm costs one unit and a miss costs *r* units, the
lowest recorded linear loss is random below *r* = 21/40, half random
between 21/40 and 43/22, and entropy above 43/22. At 240 labels, half
random had both fewer misses and fewer false alarms than pure entropy;
random and half random tie at *r* = 5/7. The adjacent policies tie at
the stated cutoffs. These are **post-hoc sensitivity checks**, not cost
estimates, operational thresholds, or evidence about new production runs.
A false alarm here is not a count of actual physical retests.

```sh
python benchmarks/agentic/steel_acquisition_tradeoff.py benchmarks/agentic/steel-acquisition-dev.json
```
