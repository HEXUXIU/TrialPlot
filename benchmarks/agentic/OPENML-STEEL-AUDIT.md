# Steel Plates Faults: the supplied predictors include the answer

Buscema, Terzi and Tastle's [Steel Plates Faults](https://doi.org/10.24432/C5J88N)
is distributed by [UCI under CC BY 4.0](https://archive.ics.uci.edu/dataset/198/steel%2Bplates%2Bfaults).
Each of its 1,941 rows contains 27 measurements and seven mutually
exclusive fault indicators. The seven indicators are **outcomes**, not
measurements. The [OpenML mirror description](https://www.openml.org/api/v1/json/data/1504)
maps `V28` through `V33` to the first six indicators and the binary target
`Class` to the seventh, Other Faults.

The pinned mirror matches all 27 source measurements in order (exact
decimal comparison) and retains the first six indicators as nominally
available inputs. Across **all 1,941 rows**, `Class=2` exactly when all six
indicators are zero, and `Class=1` otherwise. This follows from the
source's one-hot structure. The original ten folds are disjoint by row ID,
and the 27 measurement columns are unique per row, but neither fact
prevents the label leakage. A result for the supplied feature set would
not measure whether measurements can predict the fault.

Do not admit OpenML task 9967 unchanged. A new score-blind binary
protocol could explicitly drop the six outcome columns. A different
protocol could ask for all seven fault types using only measurements.
Neither can establish transfer to a different plate or production line
without source grouping evidence. Keep both protocols in one dataset
family and do not reuse official scores from the leaky task. The audit
is outside the original convenience inventory; no model was fit or scored.

```sh
curl -fL https://openml.org/data/v1/download/1592296/steel-plates-fault.arff -o steel.arff
curl -fL https://www.openml.org/api_splits/get/9967/Task_9967_splits.arff -o splits.arff
curl -fL 'https://archive.ics.uci.edu/static/public/198/steel+plates+faults.zip' -o uci.zip
python benchmarks/agentic/audit_openml_steel.py steel.arff splits.arff uci.zip
```

The mirror matches the declared OpenML MD5. Two executions reproduced the
[aggregate audit](openml-steel-audit.json) byte-for-byte. No source rows
are redistributed.

## Measurements-only training projection (unscored)

The development helper verifies the mirror and split bytes, audits fold
membership, then projects **only official fold 0 training rows** to CSV.
It keeps the 27 measurements and one target, drops the six outcome
columns, and never exports official test rows. Run it as an evaluator-side
preparation step: it reads the full public mirror into memory and is not
a sequestered trainer or evidence of access isolation.

```sh
python benchmarks/agentic/steel_train_projection.py steel.arff splits.arff train-only.csv
python -m agentic_automl check-csv --csv train-only.csv
```

Two independent exports were byte-identical (SHA-256
`095325a4b10d5a4dcf102ff01ea09809af19c832be13e232dd9dd0e5c989c44a`).
The local read-only check parsed 1,746 rows, 27 measurements, and both
classes (1,141 common / 605 other). It found zero duplicate inputs.
The CLI's proposed 1,047/349/350 row counts are subdivisions **inside the
official training partition**, not estimates of official test performance.
No model was fit or scored; this verifies an input path, not independence
between plates or benchmark eligibility.

A later [measurements-only development replay](STEEL-MEASUREMENTS-DEV.md)
fits fixed controls inside this training export; the official test rows
remain outside that replay. This does not change confirmation eligibility.
