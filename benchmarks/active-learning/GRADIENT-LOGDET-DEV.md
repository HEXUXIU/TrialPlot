# Label acquisition by implicit gradient geometry

When a batch of uncertain records points in nearly the same model
update direction, repeatedly labeling that region may teach less
than covering more directions. This probe compares a simple
determinant objective with uncertainty, feature-space diversity, and
a known stronger gradient-diversity idea. It is not a claim to invent
gradient-based active learning. See Ash et al., *Deep Batch Active
Learning by Diverse, Uncertain Gradient Lower Bounds* (ICLR 2020),
[paper](https://arxiv.org/abs/1906.03671),
[authors' BADGE implementation](https://github.com/JordanAsh/badge).
Our fixed logistic model and the deterministic determinant objective
are distinct from their deep-network algorithm. A full-pool
BADGE-style k-means++ arm is included, not a reproduction of their
published deep-model benchmark.

## Mathematical construction

For the currently fitted classifier, let `z_i` be its training-only
standardized feature vector with a constant intercept coordinate,
scaled by the square root of the number of augmented coordinates.
Let `r_i = p_i - e_argmax(p_i)`, using its probabilities and
pseudo-label, not the unknown true answer. The hypothetical output
gradient is the vectorized outer product `g_i = z_i ⊗ r_i`.
Its Gram entry is

```text
K_ij = <g_i,g_j> = <z_i,z_j> <r_i,r_j>.
```

This factorization avoids materializing all expanded gradient
embeddings or the whole square matrix K. Compare deterministic
max-min gradient distance against greedy

```text
F(S) = log det(I + Σ_(i∈S) g_i g_i^T).
```

The determinant lemma gives the marginal
`log(1 + g_j^T A_S^(-1) g_j)`, with
`A_S = I + Σ_(i∈S) g_i g_i^T`. Since A grows in positive
semidefinite order as S grows, its inverse decreases; the marginal
therefore decreases. The fixed-candidate objective is monotone
submodular in exact arithmetic, though a high objective is **not** a
guarantee of classification accuracy. Greedy does not globally
maximize it. A rank-one Cholesky update in candidate space maintains
the conditional Gram diagonal without materializing A, its inverse,
or K. Float64 residuals that are negative beyond an explicit numerical
tolerance fail; tiny negative roundoff is clamped to zero.

For a 320-candidate, 80-label, 65-augmented-feature and ten-class
example, explicit gradients alone would occupy 1,664,000 bytes at
float64. The implicit z/r arrays and 320×80 Cholesky storage contain
396,800 bytes (not including temporary vectors or other allocations).
Compared with deterministic farthest selection, log-det still spends
the additional matrix-vector refresh work, so neither theoretical
storage nor counted Gram columns is a measured latency claim.
Four unit tests cover implicit vs expanded Gram within numerical
tolerance, exact greedy choices against direct determinant evaluation
on 60 numerical fixtures, deterministic ties, and seeded sampling
without duplicates. This is not bitwise equivalence to the earlier
acquisition policies.

## Controlled development experiment

Use three already examined scikit-learn datasets: Digits, Wine,
Breast Cancer Wisconsin Diagnostic. They are development data,
not independent confirmation or a clinical model.
Use the existing canonical deduplication and stratified pool,
reserved validation and review partitions with five fixed seeds
2501–2505. **Uniform initial labeling without class-coverage oracle**:
the same shuffled pool prefix for every policy. No validation
answers are consulted; the learner is fixed StandardScaler +
LogisticRegression (C=1, max_iter=4000, tol=1e-6). At any one-class
round every policy uses uniform acquisition. In this actual experiment
there were zero fallback labels; all 60 Digits runs cover all ten
classes at final budget although three of five starts had only
nine classes. Wine and Breast Cancer starts covered all classes.
Each iteration refits from the same agreed number of labels;
no test feedback until final scoring, no classifier/parameter search.

Six fixed policies:
- Uniform random; entropy.
- Entropy + feature max-min spread (top 4× batch candidate pool).
- Gradient max-min and gradient log-det within the same top-entropy
  candidate bound. Ties in deterministic selections follow entropy
  order. Regularizer I and dimensional scaling fixed.
- Full remaining-pool BADGE-style gradient k-means++ (initial max
  gradient norm followed by probability proportional to squared
  minimum gradient distance; uniform tie fallback if all zero).
  Counts of candidate Gram columns differ, so this comparison
  matches labels, not every computational operation.

The first draft of the experiment did not include the k-means++
baseline; it was added before reading any model outcomes.
All 180 final evaluation records (3 datasets × 2 batch sizes × 5 seeds
× 6 policies) replayed byte-for-byte. Across each seed/dataset, all
initial selection and final review fingerprints and budgets match.

## Measured results

Mean final balanced accuracy (percentage), same label budget:

| Dataset / batch | Random | Entropy | Entropy spread | Gradient spread | Gradient log-det | Gradient k-means++ |
|---|---:|---:|---:|---:|---:|---:|
| Digits 20 (40→200) | 91.80 | 92.74 | 94.67 | 95.05 | 95.35 | 94.22 |
| Digits 80 (40→200) | 90.85 | 88.67 | 94.18 | 94.73 | 93.76 | 94.25 |
| Wine 5 (15→55) | 93.95 | 97.71 | 97.71 | 97.24 | 97.71 | 97.16 |
| Wine 20 (15→55) | 95.18 | 97.24 | 96.57 | 97.71 | 97.71 | 97.24 |
| Breast Cancer 10 (20→100) | 95.83 | 96.11 | 96.39 | 96.11 | 96.11 | 96.21 |
| Breast Cancer 40 (20→100) | 96.69 | 95.60 | 95.73 | 95.79 | 95.79 | 96.41 |

Digits gradient spread gained +2.32/+6.06 pp against pure entropy
and log-det +2.61/+5.08 pp; each won five of five paired seeds
for both batch sizes. But simpler entropy-spread already gained
+1.93/+5.50 pp. Log-det helped by only +0.68 pp relative to entropy
spread at batch 20 and lost −0.42 pp at 80. Wine and Breast Cancer
provide little evidence of a consistent advantage; at batch 40 in
Breast Cancer uniform random remains stronger than all alternatives.
Keep the current default.

Digits at batch 80: candidate-column entries counted across
acquisition are 50,560 for restricted gradient policies vs
157,526 for full-pool gradient k-means++, about 3.12× fewer
entries but not 3.12× total speed: different selection arithmetic,
fit time and uncertainty ranking also contribute. No extra labels.
Do not choose the gradient variant from these review outcomes and
report these same outcomes as a new unbiased evaluation. Next
use frozen choices on different grouped development sources.

Ledger: [180 per-seed results](gradient-logdet-dev.json), SHA-256
`7b37be75f34aadcc1dcb56f866d2593240961a738171389d01822cc2d6853da7`.
No new datasets admitted to the formal SOTA gate and no real
agent or human participant comparison. These overlapping within-dataset
splits do not support a general performance ranking.

```sh
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python benchmarks/active-learning/gradient_logdet_dev.py > gradient-logdet-dev.json
```
98 active-learning tests passed.
