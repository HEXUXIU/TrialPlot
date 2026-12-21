# MiniBooNE: not eligible unchanged

Byron Roe's [MiniBooNE particle identification](https://doi.org/10.24432/C5QC87)
is published by [UCI under CC BY 4.0](https://archive.ics.uci.edu/dataset/199/miniboone%2Bparticle%2Bidentification).
The pinned source has 36,499 signals and 93,565 backgrounds (130,064 total,
one fewer than the landing-page count), in that order. The
[OpenML mirror](https://www.openml.org/t/168335) matches the published
MD5 and this order, including labels; its decimal serialization is not
binary64-identical (max relative discrepancy 2.71e-16). File position
alone reveals the target. Do not expose source order or IDs as features.

The 10 official folds are complete and disjoint by row ID. There are
129,597 distinct predictor vectors in either representation. **468 test
records share an exact 50-feature vector with training in their own fold**
(34–61 per fold); one group of identical vectors has conflicting labels.
This is predictor overlap, not verified repeat-event identity. No event
or capture-group identifiers are present. Also, although the UCI landing
page says no missing values, the 468 records in that one group (457
background, 11 signal) have **all 50 features equal to -999**. No other
rows contain that exact value. This audit does not ascribe meaning to
-999, or silently treat it as blank, ordinary zero, or an error.

Each official fold's training set alone exceeds 117,000 rows, above
the product's 50,000-row local CSV cap. Using a smaller sample would
change the benchmark; freeze the same row policy for every arm first.
Do not count the supplied folds as independent-vector confirmation.
No model was trained, no ranking was run, and no source records are
redistributed.

```sh
curl -fL https://www.openml.org/data/v1/download/19335523/MiniBooNE.arff -o ml.arff
curl -fL https://www.openml.org/api_splits/get/168335/Task_168335_splits.arff -o splits.arff
curl -fL 'https://archive.ics.uci.edu/static/public/199/miniboone+particle+identification.zip' -o uci.zip
python benchmarks/agentic/audit_openml_miniboone.py ml.arff splits.arff uci.zip
```

Two full passes reproduced the [pinned aggregate audit](openml-miniboone-audit.json)
byte-for-byte. All 107 benchmark-tool tests passed.
