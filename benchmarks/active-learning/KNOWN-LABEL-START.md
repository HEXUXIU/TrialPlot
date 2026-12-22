# A cold start is not the same as starting with one known example per class

This paired development control asks how much an answer-aware starting
set can change a result **before** active acquisition has made any choice.
The built-in handwritten Digits fixture is made binary: “9” versus other.
For each of 40 fixed seeds, use a stratified 75% pool and 25% development
validation split, and a seeded random prefix of 5, 10 or 20 labels.

Both arms keep the same label count. If the prefix already contains
both answers, both arms receive identical rows. Otherwise the privileged
arm uses a view of pool labels to replace only the last row with the
first unseen row of the missing class. It cannot use validation rows.
The random arm gets no such peek; if it has only seen one answer, it
can only predict that answer. Both otherwise fit the same logistic
model with scaling fitted on that arm's acquired examples.

| Training labels | Random starts with no 9 (of 40) | No peek, mean balanced accuracy | One known answer, same count |
| ---: | ---: | ---: | ---: |
| 5 | 24 | 57.27% | 67.72% |
| 10 | 18 | 62.27% | 71.13% |
| 20 | 6 | 68.66% | 70.75% |

Two single-threaded runs on scikit-learn 1.8.0 matched [all 120
records](known-label-start-results.json) exactly. Rows in different seed
splits can refer to the same original digits, so the runs are not
independent datasets. No official test or follow-on acquisition was used;
this measures the value of **privileged start information** on one task,
not gains from a new selector. It does not estimate what a real human
will spend to find one of each. Record in advance whether labeled examples
are supplied or must be obtained; pair algorithms from the same starting
information and keep any discovery cost distinct from training-label count.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python benchmarks/active-learning/known_label_start_probe.py
```

## Follow-up: pick different-looking examples without reading answers

On the **same already-developed splits**, compare the same random prefix to
a feature-only prefix. Both start with the same random digit. For each
subsequent pick, choose the digit farthest from its nearest selected digit
using squared Euclidean distance on the 64 unscaled pixel values. Break
ties by the pre-shuffled pool order. The geometry gets the unlabeled pool
but no answers or validation vectors. It is committed before revealing
any answers; the final fit and one-class fallback are unchanged.

| Training labels | Random starts without a 9 | Diverse starts without a 9 | Random BA | Diverse BA |
| ---: | ---: | ---: | ---: | ---: |
| 5 | 24/40 | 15/40 | 57.27% | 62.56% |
| 10 | 18/40 | 10/40 | 62.27% | 68.17% |
| 20 | 6/40 | 1/40 | 68.66% | 69.89% |

Both runs matched the [120 follow-up records](no-peek-diversity-start-results.json)
byte for byte. Random matched all prior controls exactly. Diversity won
18/40, 23/40 and 25/40 paired splits at the three budgets; a gain in the
mean is not a win on every split. At five labels, it recovers about half
of the privileged-start gain here, not the full gain. Distances also
prefer unusual samples; the result does not transfer automatically to
tables with nuisance columns or differing units. No default, agent rank,
or confirmatory claim changes.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python benchmarks/active-learning/no_peek_diversity_start.py
```
