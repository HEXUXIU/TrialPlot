# Don't pick a winner when the answers are scarce

In [the preceding selection study](REGRESSION-SELECTION-DEV.md),
model selection on very few answers sometimes chooses a worse
recipe than a fixed choice. Consider instead two complementary
learned predictions: a linear ridge model and an ExtraTrees model.
A convex blend can cancel errors in opposite directions. It is
not guaranteed to beat either individual model. We compare four
fixed blending rules before measuring their outputs:

- equal-learned: one half Ridge, one half ExtraTrees, no validation
  needed;
- equal-all: one third each of median, Ridge, ExtraTrees;
- row-inverse: weights proportional to reciprocal acquired-only
  row CV MAE, all three recipes;
- group-inverse: same using group-disjoint acquired-only CV MAE.

Zero-error recipes divide the weight equally with one another
and other weights zero; nonzero reciprocal scores are scaled
by the minimum before normalizing for numerical stability.
The absolute error of a convex blend is bounded by the weighted
sum of individual absolute errors (triangle inequality), not by
the smallest error. No new labels are required.

## Matched development evidence

Replay exactly the 240 cases from the earlier study on the same
pinned public acoustic and concrete datasets, including 5
outer group splits, 4 seeds, 3 budgets and 2 acquisition strategies.
The stored raw parent ledger is verified by SHA-256. The two
selections and each candidate's acquired-only out-of-fold error
are taken from the earlier experiment. Freeze weights before
review predictions. All 720 earlier model MAEs and both acquired
record hashes reproduced exactly. Refit 480 learned models (and
240 median references) and score the actual combined predictions
on exactly the same records. No new model or blend is fitted to
outer targets. This is previously inspected development data,
not an independent final assessment, and it is not an LLM test.

The script was fixed before seeing blend scores, SHA-256
`4de064cdcb868b62be1543449ab3ab5cbc26adcfc550edfbab567185114435d7`.

### Mean absolute error, acoustic (dB)

|Acquisition|Answers|Best fixed¹|Row CV|Group CV|Equal learned|Equal all|Row inverse|Group inverse|
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|Uniform|12|5.502|5.498|5.829|5.277|5.216|5.235|5.262|
|Uniform|24|4.323|4.622|4.669|4.355|4.637|4.558|4.566|
|Uniform|48|3.984|3.992|4.047|3.771|4.199|4.085|4.073|
|Centers|12|3.991|4.041|4.053|4.092|4.387|4.247|4.227|
|Centers|24|3.952|3.953|3.937|3.828|4.155|3.988|4.002|
|Centers|48|3.738|3.859|3.860|3.565|3.917|3.744|3.742|

### Mean absolute error, concrete (MPa)

|Acquisition|Answers|Best fixed¹|Row CV|Group CV|Equal learned|Equal all|Row inverse|Group inverse|
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|Uniform|12|11.856|12.908|12.930|10.986|11.382|11.428|11.501|
|Uniform|24|9.970|10.263|10.441|9.267|10.143|10.046|10.028|
|Uniform|48|8.157|8.296|8.296|7.986|9.270|8.883|8.878|
|Centers|12|11.085|11.561|11.742|11.080|11.507|11.368|11.438|
|Centers|24|10.316|10.461|10.463|10.247|10.970|10.743|10.756|
|Centers|48|9.338|9.398|9.449|9.081|10.206|9.826|9.833|

¹ Lowest mean among fixed median/Ridge/ExtraTrees for each cell,
chosen retrospectively only for comparison. Twenty paired
cases per cell. Not a predictive recipe selector.

Equal learned beats row CV in 86/120 acoustic and 93/120 concrete
cases, and beats the retrospectively best fixed mean in 10/12 cells
across both tables. Averaged separately over the equally populated
cells, MAE improves 4.328 → 4.148 dB (4.15%) and 10.481 → 9.775 MPa
(6.74%). The mean of each run's largest observed absolute error
changes 17.368 → 16.535 dB and 39.062 → 35.930 MPa (4.80%, 8.02%).
This is the *mean of maxima*, not a bound for a future prediction.
The equal-all and inverse weighted methods sometimes reduce maxima
further, but do not reliably improve MAE. At 12 representative acoustic
answers the linear-only rule remains stronger in mean (3.991 vs
4.092 dB); 24 uniform acoustic likewise 4.323 vs 4.355 dB.
There is no uniform improvement or confidence claim from these
overlapping folds and two development sources.

## Cost ledger and next step

Equal-learned uses two final learned fits, compared with six CV fits
plus one selected final fit at most for one CV selector. It needs
no separate validation labels within this protocol, but retains
**both** learned models and performs both predictions at inference.
A single predetermined fit is cheaper still. Model storage,
prediction time, and deployment overhead are not measured in this
experiment: no speed, memory, or losslessness claim. The inverse
methods add validation fits and a third median reference, not
clearly worthwhile here. Evaluate the simple two-model blend under
a separately frozen, previously unseen group-based benchmark and
measure actual serving cost before changing the product's default.
Model agreement alone does not certify accuracy.

## Reproduction

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
 python regression_blend_dev.py airfoil.zip concrete.csv > result.json
python -m unittest test_regression_blend_dev
```

Two complete runs matched byte-for-byte. Compressed ledger SHA-256
`c74239c7d911309b9f146f6cbc98c4f9569729ef8bf76fe91c18d8ebf459f9a9`;
119,048-byte raw SHA-256
`7e860d7eac06469de76578c578b877485cec6cbd8ce564367ba560eb480a4837`.
Three focused numerical tests (extreme finite/zero error, invalid
scores, cancellation and convexity), 126 active-learning tests
passed. No product default, public launch, or SOTA claim.
