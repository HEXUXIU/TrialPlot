# Shuttle: retain the lineage, not an independent-time claim

[UCI Statlog (Shuttle)](https://archive.ics.uci.edu/dataset/148/statlog%2Bshuttle),
DOI [10.24432/C5WS31](https://doi.org/10.24432/C5WS31), CC BY 4.0,
documents the first numerical attribute as time and the published
record order as randomized. [OpenML task 146212](https://www.openml.org/t/146212)
uses a mirror whose 58,000 integer records, including the outcome and
order, match UCI train followed by UCI test. The ARFF matches the
inventory's OpenML MD5. The 10 official OpenML folds each have 52,200
training and 5,800 test records; every row ID is held out exactly once.
Each row ID is distinct in the two roles.

That is not a split of timestamps or independent runs:

- With all nine predictors present, every vector is distinct.
- The time field has 76 distinct observed values. Across the
  OpenML folds, 57,989 of 58,000 test records share their recorded
  time value with at least one training record in the same fold.
- If the time column is simply removed, 3,706 of 58,000 test
  records have the same remaining measurements as a training record
  in the same fold. Dropping a column does not by itself give a clean
  comparison. The original UCI train/test cut is not an escape hatch:
14,495 of its 14,500 test records share a time value and 811 share
a predictor vector once time is dropped.

Equal time values do not identify a shared physical run, and the
randomized row order cannot reconstruct independent chronological
groups. Keep this as an audited development candidate for same-source
classification only. Do not count it toward new-time or new-run
confirmation; those require a justified time or group split, and a
class-coverage check. No models fit, no score, no registry change.

```sh
curl -fL https://www.openml.org/data/v1/download/4965262/shuttle.arff -o shuttle.arff
curl -fL https://www.openml.org/api_splits/get/146212/Task_146212_splits.arff -o shuttle-splits.arff
curl -fL 'https://archive.ics.uci.edu/static/public/148/statlog+shuttle.zip' -o shuttle-uci.zip
python benchmarks/agentic/audit_openml_shuttle.py shuttle.arff shuttle-splits.arff shuttle-uci.zip
```

The [aggregate audit](openml-shuttle-audit.json) keeps payload hashes
and counts without redistributing original records. Two runs matched
byte-for-byte; 96 benchmark-tool tests passed.
