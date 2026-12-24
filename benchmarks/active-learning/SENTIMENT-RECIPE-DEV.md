# More text recipes are not automatically better

We tested whether a broader candidate menu improves text classifiers at
the same labelled-example budget. It does not show a consistent gain.
This uses the already-examined [sentiment-transfer development
splits](SENTIMENT-TRANSFER-DEV.md), not a new confirmation experiment.
All original data, canonicalization, seeds, fit/validation/review
indices and three baseline recipes stay unchanged.

## Two additional fixed recipes

* Concatenate separately L2-normalized sparse word 1–2 gram and
  character 3–5 gram TF-IDF features, each with at most 20,000
  terms, then logistic regression with C=1.
* A binary word 1–2 gram count variant inspired by Wang and Manning,
  [Baselines and Bigrams](https://aclanthology.org/P12-2018/),
  ACL 2012. On the fit set only, add one to each class's per-term
  document counts. Divide each smoothed count vector by its sum,
  take log positive minus log negative, and multiply the sparse
  binary features by this vector. Fit LinearSVC with C=1 and
  squared hinge loss. This is a simplified NBSVM variant, not
  reproduction of the paper's interpolated model or its reported
  benchmarks.

No external model or GPU. Every vocabulary, IDF, class count and
classifier is fitted only on the assigned 120 or 480 fit labels.
Each arm uses 160 validation labels to compare candidates, with
fixed menu order breaking ties. Select best original recipe and
best expanded recipe on validation alone; score only those selected
models on the same 200 review labels. All 48 original selected
recipes, validation-score vectors, review correct counts and scores
matched the earlier JSON ledger exactly. The new candidates were
not modified in response to these review scores.

## Results

Equal-source mean over 12 matched evaluations per cell: three
review sources times four seeds. Win/tie/loss is for the expanded
menu on the review, compared to the baseline menu. Byte figures
are mean Joblib compressed sizes of the two selected models
for the same evaluations; not runtime memory or speed.

| Fit labels | Preparation | Original BA | Expanded BA | W/T/L | Mean original→expanded bytes |
|---:|---|---:|---:|---:|---:|
| 120 | Same source | 69.00% | 68.67% | 0/10/2 | 62,851→54,661 |
| 120 | Other two | 66.38% | 65.88% | 4/6/2 | 82,879→88,220 |
| 480 | Same source | 77.50% | 77.46% | 1/8/3 | 155,009→117,367 |
| 480 | Other two | 69.92% | 69.83% | 4/6/2 | 172,634→166,033 |

At 480 labels, the same-source menu saved some model bytes but
slightly lowered mean accuracy and had three losses against one
win; the cross-source menu also fell slightly. At 120 labels the
cross-source expanded menu was larger on average and less accurate.
The additional 2 fits (5 instead of 3, +66.7% recipe fit count) use
the same labels, but do not respect an equal-fit/compute budget.
This is a menu expansion, not evidence of outperforming AutoML.
The current three-recipe product menu stays unchanged. Repeated
200-row review visits overlap across seeds and budgets. None of this
establishes generalization to new corpora or SOTA. The full paired
ledger includes all five validation scores and scores/sizes for both
selected recipes, including unfavorable outcomes.

## Reproduce

Use the pinned archive and environment in the original transfer study.
```sh
export PYTHONPATH="$PWD" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python benchmarks/active-learning/sentiment_recipe_dev.py /tmp/sentences.zip > /tmp/text-recipes.json
cmp /tmp/text-recipes.json benchmarks/active-learning/sentiment-recipe-dev.json
(cd benchmarks/active-learning && python -m unittest test_sentiment_recipe_dev)
```

48 evaluations × 5 fits = 240 fits per replay. Tests check the
ratio against exact small smoothed count arithmetic, fit-only
vocabulary, score/selection isolation and overlap refusal.

Two process replays took 31.148 and 33.989 seconds and produced
identical ledgers (SHA-256
`9ab0fe33d477661776771187c6196f263b5e46f5524d609c27a59979a76a9ea0`).
Timing covers the full expanded experiment and serialization of the
selected models, not isolated baseline versus expanded timings.
All 83 active-learning tests passed.
