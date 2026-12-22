# Same measurements in different units can change which examples get labeled

This development countercheck transfers the fixed
[feature-only first-batch procedure](KNOWN-LABEL-START.md) from handwritten
digits to scikit-learn's built-in Wine data. The binary task is class index
2 versus the rest. The 40 seed-specific, stratified 75%/25% pool/validation
splits reuse Wine records across seeds. The first row and budgets are
paired; no pool labels or validation features enter the selection rule.

Compare random to farthest-first on original columns or columns scaled to
unit standard deviation using only the unlabeled pool. As an explicit
unit-change control, divide proline values by 1024 **for selection only**.
The learner always uses the original selected records, with scaling fitted
on the selected labeled examples. Both classes use the same fixed logistic
fit; a single-class prefix uses the same constant fallback as the Digits
probe. No held-out results select a preprocessing rule.

| Labels | Random BA | Raw geometry | Raw with proline rescaled | Pool-scaled geometry (both units) |
| ---: | ---: | ---: | ---: | ---: |
| 5 | 87.52% | 71.73% | 73.09% | 91.73% |
| 10 | 96.50% | 85.15% | 95.63% | 96.91% |
| 20 | 98.14% | 95.42% | 98.20% | 97.89% |

Every original raw prefix changed order or membership after that rescaling
(120/120); all corresponding pool-scaled prefixes, and their predictions'
scores, stayed the same (120/120). Pool scaling recovered the early mean
but did not beat random at 20 labels. This is a stress test on one dataset,
not a claim that standardization fixes nuisance features, arbitrary unit
conversions, or deployment behavior. It does not pick a new product default.

Two CPU runs returned the same [120 records](wine-cold-start-units-results.json)
with scikit-learn 1.8.0. Run from the repository root:

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python benchmarks/active-learning/wine_cold_start_units.py
```
