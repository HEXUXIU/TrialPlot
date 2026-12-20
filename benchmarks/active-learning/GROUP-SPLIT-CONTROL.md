# No duplicates does not mean no specimen leakage

Run with the project's Python dependencies, from the repository root:

```sh
OPENBLAS_NUM_THREADS=1 python benchmarks/active-learning/group_split_control.py
```

We generated 200 labeled synthetic specimens, each with a distinct random
eight-dimensional fingerprint and five nearby rows. Each fingerprint is
independent of the binary specimen label; the labels are balanced. All 1,000
rows are numerically distinct. This deliberately constructs an overlap stress
case rather than estimating how often an ordinary random row split overlaps.

Both arms score the same 40 rows (one per test specimen) with 1-NN and 80
training rows, one per training specimen (40 per label). They share 40
non-test training specimens. The overlapping arm fills its other 40 slots
with distinct sibling rows from the test specimens; the group-held arm uses
40 different non-test specimens. No test row is present in training.

| Seed | Fingerprint only: overlap | Fingerprint only: group held | Stable signal: overlap | Stable signal: group held |
|---|---:|---:|---:|---:|
| 201 | 100% | 42.5% | 100% | 100% |
| 202 | 100% | 60.0% | 100% | 100% |
| 203 | 100% | 57.5% | 100% | 100% |
| 204 | 100% | 60.0% | 100% | 100% |
| 205 | 100% | 42.5% | 100% | 100% |
| Mean | 100% | 52.5% | 100% | 100% |

Cells show balanced accuracy. The intentionally easy positive control adds
a strong noisy class-associated measurement common to all specimens, so
performance can generalize to unseen specimens. Its synthetic measurement is
not a recommendation to use features derived from target labels in real work.
The 47.5-point gap in the fingerprint condition illustrates group leakage
in a constructed problem, not a typical gap size or a real application.
This standalone experiment predates and does not exercise the CLI
`--group-column` feature. No real specimen, user or medical data
was used. Raw per-seed metrics are in `group_split_control.jsonl`.
