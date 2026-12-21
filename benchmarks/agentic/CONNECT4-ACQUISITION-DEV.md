# A fresh development check for label acquisition

Letter and MAGIC had opposite responses to uncertainty sampling. The
mixed policy sat between random and entropy on both. Does it also work
on a task not used in those comparisons?

Use the pinned [OpenML Connect-4 task](https://www.openml.org/t/146195),
folds 0–2 and the same seeds 611 and 612, 100 shared initial requests
plus three rounds of 100. Freeze all policies and model parameters
from the previous comparison. This code uses each cell's two explicit
occupancy flags, the same [round-trip encoding](connect4_train_probe.py)
as the prior unscored training-only check. The full data have no
duplicate or mirror-equivalent boards. Omitted folds are not scored.

This benchmark executes on arrays, not through TrialPlot's CSV CLI;
it does not establish that the product supports this feature width.
The label oracle reveals only requested fit labels, with the same
seeded initial batch for all three arms. No training or scoring choice
is made based on the final examples. The official test partition
remains same-distribution, not an unseen game type or family of
related positions. This is a development probe, not SOTA evidence.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python benchmarks/agentic/connect4_acquisition.py data.arff splits.arff
```

## Result at 400 labels

Mean balanced accuracy (mean per-class recall), equal weight per fold
and seed:

| Policy | Balanced accuracy | Difference from random |
| --- | ---: | ---: |
| Random | 45.90% | reference |
| Entropy | 45.71% | −0.19 pp |
| Half random | 46.69% | +0.79 pp |

Half random wins 5/6 against random (range −1.75 to +2.79 pp) and 4/6
against entropy. Related folds and seeds are not independent task
replications. The best mean remains below 47% and would not justify
production use. This is one extra task's result, not a reason to swap
the default. In particular, the [Letter and MAGIC development results](EXACT-VECTOR-DEV-FOLDS.md#reserve-half-the-requests-for-exploration)
still favor different controls. The ratio remains fixed rather than
choosing a winner after seeing this task.

[Replay ledger](connect4-acquisition.json) includes per-pair scores,
predicted-output and batch digests, test counts, and requested label
counts by class. Two fresh processes produced identical ledger bytes.
