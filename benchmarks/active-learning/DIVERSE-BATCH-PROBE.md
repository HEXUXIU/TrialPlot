# Should one label request cover more of the batch?

When several uncertain cases look alike, another near-copy may teach the
model less than a different uncertain case. This development probe keeps
the most uncertain case, then greedily picks whichever of the top **4× the
batch size** uncertain cases has the largest minimum squared distance to
the cases already selected in this batch. Distances use the existing
logistic pipeline's scaler, fit on acquired labels only. Ties use entropy
rank. This is a simple diversity heuristic, not an assertion of a new
algorithm or a default change.

All four arms use the current TrialPlot canonical deduplication and
stratified pool/validation/test partition, the same fitted logistic
pipeline and one CPU worker, seeds 301–310, and exactly the same initial
labels, purchased budget and evaluation batch within each split.
Starts are class-covered using already-known pool labels; acquisition
later receives only features and the model, plus labeled validation
data for the critic. No test feedback is used until the model at the
predeclared final budget is fitted. Digits uses 40 initial / 200 final
training labels and Wine uses 15 / 55. This is a fixed-learner simulation,
not a matched live-agent or new independent dataset evaluation.

| Dataset | Acquisition batch | Random | Entropy | Critic | Entropy + spread | Spread − entropy (pp; paired split bootstrap 95% interval) |
|---|---:|---:|---:|---:|---:|---:|
| Digits | 20 | 92.06% | 94.06% | 93.98% | 95.11% | +1.06 [0.59, 1.44] |
| Digits | 80 | 91.64% | 91.81% | 90.99% | 94.45% | +2.64 [1.58, 3.74] |
| Wine | 5 | 97.48% | 98.38% | 98.38% | 98.05% | −0.33 [−1.00, 0.00] |
| Wine | 20 | 98.57% | 97.57% | 97.57% | 98.14% | +0.57 [−0.71, 1.95] |

On Digits, spread won against equal-batch entropy in 9/10 small-batch
and 10/10 large-batch splits. The large-batch spread arm used two
requests rather than eight and descriptively scored 94.45% vs 94.06%
for small-batch entropy. That cross-batch contrast was not the paired
interval above. On Wine, the small-batch spread arm won no splits
against entropy, and large-batch random still led. Keep the existing
default; test when geometry and batch size justify using spread.

Two runs gave byte-identical JSON (160 evaluation records), with a
matching start hash, test hash and validation-label count across all
arms per seed. These intervals resample overlapping splits of familiar
datasets, not independent datasets; all contrasts are exploratory.
Do not read them as population generalization or external rankings.

```sh
# From the repository root, in an environment with TrialPlot dependencies.
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  python benchmarks/active-learning/diverse_batch_probe.py > diverse-batch.jsonl
```

Tested with Python 3.12.16, NumPy 2.3.5 and scikit-learn 1.8.0.
See [per-run scores and acquisition fingerprints](diverse-batch-scores.csv).
