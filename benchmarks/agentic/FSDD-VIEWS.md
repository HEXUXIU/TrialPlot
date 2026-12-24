# Speech digits: match the signal representation to the idea

This development experiment addresses one narrow task: recognize a spoken
digit from a person not used for fitting, not identify a person, synthesize
audio, or transcribe general speech. See [source attribution and audit](FSDD-AUDIT.md).
Source: [Free Spoken Digit Dataset v1.0.10](https://github.com/Jakobovski/free-spoken-digit-dataset/tree/d6938f9bf1545aa66d8489fc9f1385a7abd64282),
CC BY-SA 4.0. Only aggregate scores and executable analysis code are
published; no recordings, individual features, outputs or fitted weights.
No audio playback or synthesis.

## Fixed design

Use only the 2,700 development WAV members; source official test
indices 0–4 (300 members) are never decoded. Six cyclic speaker-disjoint
folds; four speakers fit, one validates, one reviews. Every validation
and review partition has 450 examples and 45 per digit. Three seeds
2401–2403; 80 or 400 training labels, balanced by digit and speaker,
with the 80-record subset nested within the 400-record subset.
The fitting rows are identical across recipes within each comparison.
No speaker ID as a feature. Validation and review labels also count
toward the evaluation's information budget.

Each descriptor removes DC and normalizes peak, includes log duration,
and deliberately discards information. None is a lossless transform.
All features are per-record, then standardized on the selected fit
partition only:

- Envelope: RMS and zero-crossing rate in 20 time bins (41 dimensions).
- Log-mel: 25 ms Hann, 10 ms hop, 256 FFT, 24 fixed triangular
  mel filters, mean/std and four temporal means (145 dimensions).
- MFCC-like: 13 unnormalized cosine components of the same log-mel
  features, pooled identically (79 dimensions).

Two fixed learners per view: logistic C=1 and RBF SVC C=4,
single-threaded. Refuse exact cross-role descriptor collisions.
No extra tuning, no speaker recognition. Select among either the
two envelope recipes or all six by validation correct count only;
ties use listed order. Both have the same data/label budget; expanded
search spends three times the model fits. All individual review scores
are exposed **for this exploratory comparison**, not used to choose
the recorded validation winners or to claim a final independent test.

## Measured development results

Mean per-fold review accuracy (also balanced accuracy because every
digit has equal support), across six speakers and three nested seeds:

| Representation / learner | 80 labels | 400 labels |
|---|---:|---:|
| Envelope / logistic | 29.95% | 31.85% |
| Envelope / RBF | 32.40% | 36.84% |
| Log-mel / logistic | 61.38% | 68.59% |
| Log-mel / RBF | 54.06% | 65.15% |
| MFCC-like / logistic | 68.14% | 71.74% |
| MFCC-like / RBF | 68.94% | 76.67% |
| Envelope menu selected by validation | 31.94% | 36.20% |
| Expanded menu selected by validation | 66.46% | 70.74% |

At 80 labels, selected correct counts 2,587/8,100 vs 5,383/8,100
(+34.52 pp), 17 wins, one tie. At 400 labels, 2,932/8,100 vs
5,730/8,100 (+34.54 pp), 18 wins. Counts repeat records across seeds,
not 8,100 independent people or clips. The best fixed MFCC-like RBF
recipe is stronger than the selected expanded menu on the review set;
a single validation speaker is imperfect for cross-person transfer.
In particular, expanded selection at 400 labels averages only
52.22% for its weakest review speaker and 89.56% for its strongest.
More labels and a larger menu do not prove reliable recognition.

With the same task and training labels, the specialized spectral
representation is much more useful than a generic time-envelope
baseline. This does not show that an autonomous agent discovered it,
that the representation is optimal, or that it generalizes to other
audio tasks. Only six people, development folds reuse the speakers and
the source has been used in other project experiments. No IID suite
admission, no SOTA claim, no automatic default or shipping audio model.
A user-facing workflow would need explicit label meaning and recording
conditions, independent evaluation, and actual usability testing.

## Reproduction

Fetch the exact archive listed in the audit, then from repository root:

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python -W error benchmarks/agentic/fsdd_views.py fsdd.zip > fsdd-views.json
```

216 fits per replay; NumPy 2.3.5, scikit-learn 1.8.0.
[Aggregate ledger](fsdd-views.json), SHA-256
`807933c618f0e6dd6d17e19425348ea6aaaf9389906f4bdc26045837f30009cb`.
No wall-time or compute-normalized ranking claimed.
