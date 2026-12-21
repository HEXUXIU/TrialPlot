# How sensitive is sample selection to irrelevant columns?

The [earlier probe](DIVERSE-BATCH-PROBE.md) spread uncertain examples out
in standardized feature space before requesting labels. Here we stress
**only** the distance calculation with random columns. The classifier,
fitting features, entropy scores for any given fit, and label budget are
not perturbed. An accuracy change therefore goes through which labels
were acquired, not through feeding noise into the model.

Run the larger batch from that study: Digits 40 initial / 200 total / 80
per request; Wine 15 / 55 / 20. Use the same ten development split seeds
301–310, initial labels, validation/test partitions and logistic learner.
In each split, generate fixed per-record independent standard-normal
noise from a separate seeded generator. Append 0, 64 or 256 columns
only after scaling the candidates' real features. The two nonzero
conditions draw separately shaped arrays, not nested subsets. Ranking
still begins with the same entropy calculation; distances are only used
inside the top (4 × batch size) uncertain candidates. No test or pool
labels determine these distances. Plain entropy is run as a negative
control at each width; all its records are exactly unchanged.

| Dataset | Noise columns | Plain entropy | Entropy + spread | Spread vs. no-noise spread (pp) |
| --- | ---: | ---: | ---: | ---: |
| Digits | 0 | 91.81% | 94.45% | — |
| Digits | 64 | 91.81% | 94.07% | −0.39 |
| Digits | 256 | 91.81% | 93.88% | −0.57 |
| Wine | 0 | 97.57% | 98.14% | — |
| Wine | 64 | 97.57% | 97.67% | −0.48 |
| Wine | 256 | 97.57% | 97.39% | −0.75 |

Balanced accuracy is the mean of class recalls. Both noise conditions
changed the ordered acquisition fingerprint on all ten splits of each
dataset. At width 256, the split-paired bootstrap interval for the
change vs. clean geometry was [−1.08, −0.11] pp on Digits and
[−1.75, +0.24] pp on Wine (10,000 draws, seed 2601, percentile
intervals; resample the ten within-split differences). Digits still
beats plain entropy in 8/10 splits; Wine goes from +0.57 to −0.18 pp
on average relative to plain entropy. Overlapping holdouts and synthetic
columns make this a sensitivity check, not a generalization guarantee
or a calibrated estimate for a real table. Don't change the CLI default
or recommend deleting actual fields on this alone. A next comparison
should specify alternative geometry before scoring a new dataset.

Reproduce from the repository root (CPython 3.12.16, NumPy 2.3.5,
scikit-learn 1.8.0 in this run):

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=. \
  python benchmarks/active-learning/nuisance_geometry_probe.py
```

The [120 raw records](nuisance-geometry-scores.jsonl) were identical in
two runs and include split/acquisition fingerprints. This extension does
not change the earlier probe's 160 original scores or acquisition
fingerprints when noise is disabled.
