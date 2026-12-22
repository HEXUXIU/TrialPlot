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
