# When the answer is a number, not a category

A material's strength, a heating load, or the time a task takes may
be a numerical result. The new separate **read-only preparation**
command checks a local numeric CSV without treating every distinct
answer as a classification category. It does not train, score, or
export a regressor yet. The existing classification commands are
unchanged.

```sh
python -m agentic_automl check-numeric-target --csv measurements.csv --target heating_load --feature-column wall_area --feature-column glazing_area --group-column design_id
```

Explicitly name one answer column and every measurement the future
predictor should be allowed to see. Other columns are ignored, including
other numerical outcomes. If several rows belong to one building
design, specimen or device, supply its group ID to keep those rows
together. If you are predicting new designs, a row-level split can
give a misleading impression even with no duplicated measurement.
The [Energy Efficiency development study](../benchmarks/active-learning/ENERGY-REGRESSION-DEV.md)
illustrates that distinction.

The command returns row and group counts for a proposed training pool,
model-choice partition and reserved review partition, plus fingerprints
of the exact CSV snapshot, column roles and row memberships. A seeded
shuffle divides whole groups by count: two fifth-sized parts for
validation/review, and the remainder for training. With no group
specified each row is its own group. Unequal group sizes can yield
unequal row counts; a too-small planned partition is refused rather
than silently splitting groups. This is a simple explicit proposal,
not a proof that all possible group splits have been explored.
At least 20 distinct rows, at least five groups when explicitly
grouping, and 8/4/4 rows respectively in the resulting partitions are
required. These are local bounds, not evidence of sample sufficiency.

Up to 20,000 rows, 64 named numeric inputs and a 25 MB CSV are allowed.
Blank or nonfinite named values cause a local error. Exactly repeated
numeric input vectors, including signed zero, require clarification
before a split is proposed; different answers may be legitimate
measurement noise, so the command neither erases records nor presumes
an incorrect answer. Group identifiers are trimmed and compared
case-sensitively. Output includes column names and counts but no raw
numerical answers, feature vectors or group IDs. No file is written
by the command. Fingerprints and counts do not prove units, measurement
independence, suitable model performance, or that any model was trained.
