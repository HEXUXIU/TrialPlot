# Development: whole-picture fit on real bean leaf photos

The source is the [Makerere AI Lab Beans dataset](https://github.com/AI-Lab-Makerere/ibean),
released 2020-01-20 under MIT according to its creators, with field
photographs and labels from Makerere AI Lab and Uganda's NaCRRI.
The [creator's Hugging Face dataset](https://huggingface.co/datasets/AI-Lab-Makerere/beans)
also lists MIT. The original Google Storage train link returned HTTP
403; used the creator-hosted copy at pinned revision
`27aa014ce09b193e1a6f58112d4a66e0eddb69c5`:

```sh
curl -fL 'https://huggingface.co/datasets/AI-Lab-Makerere/beans/resolve/27aa014ce09b193e1a6f58112d4a66e0eddb69c5/data/train.zip' -o beans-train.zip
python benchmarks/local-workflow/beans_square_dev.py beans-train.zip beans-dev
```

Archive SHA-256
`284fe8456ce20687f4367ae7ad94a64577e7f9fde2c2c6b1c74340ab5dc82715`.
The preparation script checks the archive digest, recognizes only
explicit train/category/number JPEG members, rejects duplicate
member identities, never extracts archive paths and writes the
original member bytes unchanged to a new directory. For each
category take the first 120 eligible distinct 500×500 RGB examples
in numeric filename order, and the next 20 for separate later
evaluation. No unsupported original representation or pixel
repeat was encountered in this selection (zero skips). No
official validation or test archive accessed. No raw images,
labels or model files included in the repository.

Original: 360 photos, 120/category, 49,948,118 compressed bytes,
90,000,000 pixels, no exact pixel groups repeated. This fits the
100 million pixel per-table budget; the full training archive
would exceed it. Original CSV SHA
`f172208a1271c218602ecd8df9861a3142b10bdf566169583c3c09124c9bbf2a`;
ordered image bytes SHA
`2032c5021a3286a6f2244e77c4e8f7e1fe3707d04e73c78128b76c60f1b9ed14`.
Later: 60 distinct photos, 20/category, CSV SHA
`51815df9cb099199e1aa985ecb73e0e1d02d3404d0ebdfbf7ee19c1d5a94fa2b`;
ordered image bytes
`89abf7fcb22432d2e071e831ec05bb3c36a1270bdb038ce41753eed0fb21eec3`.

## Matched development runs

Choose both views before scoring their held-out review. Each
uses the complete photo, square fit with Lanczos downscale
from 500×500 to 32×32 or 64×64, no crop. Fit 60/category,
validation 20/category, held-out in-table review 30/category,
same seed 1701. Identical split archive SHA
`543bab708cd94be35820474dfdb5a8750947667afa5ee290ea5c05b4ffd753ad`.
Each view independently evaluates the same three fixed pixel
recipes. Both selected views have 360 distinct prepared inputs
and later 60 distinct prepared inputs disjoint from the
original prepared set. No feature selection based on review.

```sh
python -m agentic_automl check-image-data --csv beans-dev/original.csv --root beans-dev/original --image-column file --target answer > audit.json
for side in 32 64; do
  python -m agentic_automl draft-image --csv beans-dev/original.csv --root beans-dev/original --audit audit.json --image-view original-rgb --fit-square "$side" --validation-per-category 20 --review-per-category 30 --seed 1701 > "draft-$side.json"
  python -m agentic_automl run-image --csv beans-dev/original.csv --root beans-dev/original --draft "draft-$side.json" --training-per-category 60 --output "run-$side"
  python -m agentic_automl check-image-model --bundle "run-$side" --original beans-dev/original.csv --original-root beans-dev/original --csv beans-dev/later.csv --root beans-dev/later --trust-local-model
done
```

| Whole-photo view | Validation (logistic / ExtraTrees / RBF) | Selected | In-table review | Later review | Model bytes | First complete run |
| --- | --- | --- | --- | --- | --- | --- |
| 32×32 | 35 / 38 / 38 of 60 | ExtraTrees (tie order) | 49/90 (54.44%) | 42/60 (70.00%) | 117,895 | 7.399s |
| 64×64 | 35 / 37 / 38 of 60 | RBF | 50/90 (55.56%) | 43/60 (71.67%) | 4,231,488 | 11.800s |

32×32 in-table per-category correct 13,18,18 of 30; later
11,15,16 of 20. 64×64 in-table 13,20,17; later 13,15,15.
The largest view is 35.89× larger as an exported model yet
scores only one more correct on each review batch. The recipes
selected differ, so the size gap is not caused purely by grid
size. Both have at least 40 errors in the 90-picture review,
including 17 missed angular-leaf-spot examples. Times are
individual full local runs (audit/fit/review/export), not
isolated or stable latency improvements.

The later batch comes from the same official train archive.
No distinct field, plant, leaf or camera IDs are established.
Exact original and prepared pixel overlap checks are not
guarantees against different photographs of the same specimen.
Neither score is a disease diagnosis, a new-farm guarantee
or a claim of SOTA. The same three-recipe menu proves a real
large-photo local workflow but is not a strong disease
recognizer. Keep original images and allow the researcher to
choose what distinctions matter before proposing richer
color or texture representations. Do not automatically prefer
64×64, or further tune on these two review batches and call
them a new test.

## Replay and audit

Second independent preparation and both complete training/review
runs with Python socket operations denied matched all 420
original JPEG bytes, both CSVs and all four export files for
each view. An independent Pillow resize/reloaded-model recount
reproduced the 49/42 and 50/43 correct counts. The later review
JSON and bundle hashes stayed identical.

Model SHA-256 for 32×32:
`8e2a155098a4d72c884516793fdb808e5225c179c832638eaced237648b5d08b`;
for 64×64:
`f2a6b125a0df06ea146a54adc9b76a0dbef1881fd8ed38934cfc993477f97c98`.
Report hashes:
`fab13865699579af44100feb76f13db13d7a7e5b585e88bbb1a99c87784c9790`
and
`45b64d6c8933ec044286c7ba9c2b0d62195fd40502103ac6397967e8916ded1d`.
Six local-workflow tests pass, including new preparation
hash, member identity and path pattern tests.
