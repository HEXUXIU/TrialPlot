# Text classification: training a little model for a new source

TrialPlot's shipped local workflow currently supports numerical
tables and rolling forecasts, not natural-language model training.
This development study investigates a bounded CPU-only text
classification route before adding a user-facing workflow.
It is not a language model, broad NLP benchmark, or SOTA result.

Source: Dimitrios Kotzias (2015),
[Sentiment Labelled Sentences](https://archive.ics.uci.edu/dataset/331/sentiment+labelled+sentences),
UCI, DOI [10.24432/C57604](https://doi.org/10.24432/C57604),
CC BY 4.0, associated with Kotzias, Denil, De Freitas and Smyth,
*From Group to Individual Labels Using Deep Features*, KDD 2015.
The public dataset contains 500 positive and 500 negative
sentences from each of three review sources (Amazon products,
IMDb films, Yelp restaurants). It intentionally emphasizes clear
sentiment, not neutral or ambiguous text. The archive and three
physical LF-delimited source files are fingerprinted. Embedded
Unicode line-separator characters in IMDb are part of a sentence,
not two separate records.

## Before training

Canonicalize NFKC, casefold and collapse whitespace, also used
as the model's actual text input. 3,000 source records map to
2,979 canonical strings; 19 repeated groups contain 40 records.
One exact canonical group occurs across sources: exclude it
from all sources. No conflicting-label group was found.
Keep one representative for each remaining within-source group,
retaining 2,978 distinct texts (Amazon 986, IMDb 996, Yelp 996).
No raw text is copied into the repository or aggregate ledger.
This is an exact canonical-text separation check, not proof of
near-duplicate separation, reviewer independence, or absence of
shared underlying reviews. Canonicalization may remove relevant
case/formatting information on other tasks.

## Matched protocol

For each target source, four fixed seeds, training budgets 120
and 480, choose 200 balanced review statements in that source,
identical across arms and both budgets. Same-source training
and validation draw from the remaining texts in that target
source. Cross-source training and validation draw equally from
the other two sources and cannot see any target-source record.
Each arm has 160 validation labels and exactly the stated
balanced fit label count. The 120-label fit set is a prefix
subset of the 480-label selection (permutation per class), with
an identical validation split. An initial exploratory sampling
pass used separate random choices; it was revised to this nested
protocol so budget changes would not resample validation.
Both protocols are development, not prospective confirmation.

This is **retrospective stratified sampling using known labels**.
The costs listed are classifier and selection labels, not the
cost of acquiring labels when all answers are unknown. No claim
of label-efficient active learning from this experiment.
All candidate vocabulary, inverse document frequencies and
classifier parameters are fitted on fit records only:
word 1–2 gram TF-IDF / logistic regression, char 3–5 gram
TF-IDF / logistic regression, word-count 1–2 gram / Complement
Naive Bayes. All vocabulary sizes capped at 20,000, fixed
hyperparameters including alpha/C=1. Select on validation
balanced accuracy only, ties by fixed recipe order, then evaluate
only the selected recipe on the review texts. Both arms use
identical model menu and budgets; no LLM, service or GPU.

## Aggregate development results

Each value is mean balanced accuracy (%) over four 200-row
review visits for that source.

| Target | Fit labels | Same-source | Other two sources only |
|---|---:|---:|---:|
| Amazon | 120 | 71.50 | 68.13 |
| Amazon | 480 | 80.88 | 73.50 |
| IMDb | 120 | 68.13 | 63.50 |
| IMDb | 480 | 75.13 | 65.50 |
| Yelp | 120 | 67.38 | 67.50 |
| Yelp | 480 | 76.50 | 70.75 |
| Equal-source mean | 120 | 69.00 | 66.38 |
| Equal-source mean | 480 | 77.50 | 69.92 |

With 480 fit labels, moving to different sources costs 7.58
percentage points on average, versus 2.63 points at 120 fit
labels. Four times as many fit labels improves both arms,
but does not erase the source gap. Model choice varies even
within a source: no one recipe is dominant. The literal
balanced constant baseline would be 50%. Each budget contains
2,400 review row-visits, overlapping across seeds and identical
across arms; these are not independent new annotations or
a statistical significance estimate.

A model may work on the material supplied by the user yet
fail on a genuinely different setting. The discussion/workflow
should ask where it will be used, distinguish the origin of
future examples, and not silently reuse a random-record score
as proof of generalization. Domain-aware evaluation remains
required; no universal model or SOTA claim.

## Reproduce

```sh
curl -fLsS 'https://archive.ics.uci.edu/static/public/331/sentiment+labelled+sentences.zip' -o /tmp/sentences.zip
export PYTHONPATH="$PWD" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python benchmarks/active-learning/sentiment_transfer_dev.py /tmp/sentences.zip > /tmp/sentiment.json
cmp /tmp/sentiment.json benchmarks/active-learning/sentiment-transfer-dev.json
(cd benchmarks/active-learning && python -m unittest test_sentiment_transfer_dev)
```

Archive SHA-256
`afc26626d710899948693e1a61405dce197f57ffa719fa1130d346b4cc095343`;
file digests recorded in script. 24 paired evaluations, 48 arms,
144 candidate fits per replay. Two final process runs (12.575
and 11.768 s) produced byte-identical aggregate ledgers SHA
`98b6c1792a41effcc07619ed2473726c1d72b8147a3fe5b0c37f75dc51642673`.
No runtime speed comparison. Three targeted tests on physical LF
parsing, exact duplicates/conflicts, disjoint nested label budgets and
fit-only vocabulary/overlap guard. All 80 active-learning tests passed.
