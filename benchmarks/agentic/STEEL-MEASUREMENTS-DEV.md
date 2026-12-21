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
