# MAGIC Telescope: an identifier nearly predicts every label

[OpenML dataset 1120 v1](https://www.openml.org/search?type=data&id=1120)
adds an `ID` column to the 10 measurements and answer in the
[UCI MAGIC Gamma Telescope archive](https://archive.ics.uci.edu/dataset/159/magic+gamma+telescope).
OpenML metadata explicitly designates `ID` as a **row identifier**.
Do not include it as a measurement in an ARFF-to-CSV conversion. With
that column removed, all 19,020 records match the UCI archive in order.
The ID equals the one-based row position, and the original file places
all 12,332 gamma records before all 6,688 hadron records.

## Deliberate bad-input control

[Task 3954](https://www.openml.org/search?type=task&id=3954) provides ten
17,118/1,902 train/test partitions. In each fold, a two-line classifier
reads **only** the row ID and learns a cutoff midway between the largest
training ID for gamma and the smallest training ID for hadron. It gets
**19,019 of 19,020 (99.995%)** test records right across all folds.
The cutoff never uses evaluation labels. This is an illustration of a
conversion mistake, **not** how OpenML specifies this task and not a
result about telescope measurements.

After removing ID, 18,905 distinct numeric vectors remain. Across the
ten supplied folds, 212 test records have a feature vector already
present in that fold's training set. Drop ID for any model run and
do not use these folds as supplied to substantiate an unseen-vector
claim. Grouping exact measurements would change the protocol and
would not verify unseen physical events; the public data are simulated.
No science-feature model was fit and the confirmatory registry is
unchanged. This audit is development evidence only.

```sh
curl -fL 'https://www.openml.org/data/v1/download/54003/MagicTelescope.arff' -o magic.arff
curl -fL 'https://www.openml.org/api_splits/get/3954/Task_3954_splits.arff' -o magic-splits.arff
curl -fL 'https://archive.ics.uci.edu/static/public/159/magic+gamma+telescope.zip' -o magic.zip
python benchmarks/agentic/audit_openml_magic.py magic.arff magic-splits.arff magic.zip
```

All three digests are pinned. Two runs returned identical
[aggregate counts](openml-magic-audit.json).

The CSV preview now warns about this narrow pattern: a numeric input
matches original record numbers in the training pool and the observed
answers occur in separate contiguous blocks. The warning is advisory. It
does not silently discard columns, identify every ID, or prove that a
sequential value has no predictive meaning. On the pinned OpenML file
converted to CSV in its original order, the import warns about input
position 1. Explicitly excluding `ID` removes that warning.
