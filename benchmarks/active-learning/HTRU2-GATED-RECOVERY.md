# Clear the answer shortage, then seek useful boundary cases?

The [previous development study](HTRU2-READINESS-RECOVERY.md) found
that high positive scores clear minimum answer counts but reduce the
downstream classifier's balanced accuracy. Here we test whether switching
from high target scores to uncertainty **after observing enough positive
answers** keeps the count benefit without the quality penalty.

## Matched design

Reuse the same pinned UCI HTRU2 archive, five same-table development
folds, eight seeds and uniform initial 60 acquired records. Six of 40
starts were already ready; keep all 34 scarce-positive starts. Each
method requests exactly 5 or 10 extra recorded answers, never more.
The prior and review sets are identical across all five arms.

The fixed arms fit one provisional standardized logistic model and
query an entire batch by high target score or uncertainty, respectively.
The sequential counterparts refit after every newly revealed answer.
The gated arm uses high target score until the observed count reaches
eight, then uncertainty. The selector can obtain only requested answers
via a callback. A single-class history falls back to the next uniform
record(s); no such fallback occurred on these starts.

All methods use the same final analytic logistic model on the acquired
records. This intentionally also measures classifiers below the product
readiness minimum; it does not override TrialPlot's training guard.
No score on a review fold decides which record to request.

## Results: 340 downstream fits, 68 paired starts/budgets

| Extra answers | Method | Clears count /34 | Balanced accuracy | Positive recall | Ranking fits per run |
|---:|---|---:|---:|---:|---:|
|5|Fixed target|30|80.03%|60.67%|1|
|5|Fixed uncertainty|19|86.41%|73.36%|1|
|5|Sequential target|30|80.04%|60.67%|5|
|5|Sequential uncertainty|18|86.91%|74.37%|5|
|5|Target then uncertainty|30|81.98%|64.34%|5|
|10|Fixed target|34|79.32%|59.24%|1|
|10|Fixed uncertainty|31|87.19%|74.87%|1|
|10|Sequential target|34|79.29%|59.15%|10|
|10|Sequential uncertainty|32|88.46%|77.45%|10|
|10|Target then uncertainty|34|85.59%|71.61%|10|

Fixed-arm confusion and count outcomes exactly reproduce the previous
study. At ten extra answers, the gated arm directs an average 3.38 of
its requests to high target scores and the remainder to uncertainty.
It clears 34/34 shortages and beats sequential target acquisition in
32/34 paired starts (+6.30 percentage points mean balanced accuracy).
However, it loses to sequential uncertainty in 29/34 starts
(−2.87 points on average); even the fixed uncertainty control is
1.60 points better on average with one-tenth the ranking fit count.
Only 11/34 gated runs both clear the count and equal or beat the fixed
uncertainty score. At five extra answers, only 5/34 do so.

**Conclusion:** partial recovery, not a Pareto improvement. The extra
label acquisition budget is equal, but the gate costs more provisional
fits than fixed batch ranking and sacrifices downstream quality relative
to uncertainty. Clearing counts does not justify a default acquisition
policy. User consent, review cost and scientific goals remain distinct.
This is conditional on the reused HTRU2 data and prior shortage, not a
new held-out survey or a generalization claim. No product policy changes.

## Reproduction

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=. python benchmarks/active-learning/htru2_gated_recovery.py /tmp/htru2.zip
```

The archive hash is checked by the existing HTRU2 reader. The
[raw integer results](htru2-gated-recovery.json) retain every paired
start, count, confusion outcome, target request count, fit count and
fallback count, and a digest of ordered acquired records.

Two final Linux CPU runs with Python 3.12, one numerical thread,
took 23.241 and 22.570 seconds for all arms, with byte-identical JSON.
All 49 active-learning tests passed (including four gated-policy
tests); tests explicitly verify that a failed request does not switch
the gate, a satisfied count switches subsequent requests, no extra
answers are requested beyond budget, and single-class fallback is
recorded. These run times are not estimates of human annotation time.
