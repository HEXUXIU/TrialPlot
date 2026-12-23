# Time to inspect a local CSV

This development baseline measures elapsed wall time from starting a fresh
Python process to receiving its answer. It compares a no-op Python process,
the header-only path, and the normal full preflight. For each preflight,
the small file is the invented parcel example; the wide file is a generated
16,000-row table with 64 numeric inputs and four answers. Neither path
fits a model. The generated fixture gives a fixed load; it is not a realistic
benchmark for model performance.

```sh
python benchmarks/local-workflow/profile_preflight.py
```

The script uses ten fresh processes per command, rotates command order
and reverses each consecutive pair, checks that stdout stays byte-for-byte
identical, and records timings and fixture digests. The sample is taken on
a shared Linux AMD EPYC 9V74 machine with Python 3.12.16, scikit-learn 1.8.0,
NumPy 2.3.5 and one-thread math settings. Timings are not an SLA, a
comparison against another product, or a cold-disk measurement. The code
under test is commit `2228843e97d14d51af48a1f4973d89e9ba0e808c`.

The [50 raw observations](preflight-baseline.json) use the uninstrumented
run. Every output digest matched an earlier run on the same fixtures.

| Command | Median (ms) | Observed range (ms) |
| --- | ---: | ---: |
| `python_noop` | 14.6 | 11.4–19.5 |
| `header_small` | 1360.5 | 1282.1–1648.9 |
| `header_wide` | 1422.7 | 1226.4–1651.8 |
| `check_small` | 1369.2 | 1276.6–1691.9 |
| `check_wide` | 1735.8 | 1584.0–1994.7 |

A separate Python import trace showed that the header-only command loads
the full ML core even though it only parses column names. The core import
alone was 1.13 seconds cumulative in that traced invocation. Import tracing
changes timing, so this is attribution, not time to subtract from the wall
clock. The next optimization to test is moving the unchanged header parser
behind a lightweight CLI entry path. To count as a win, preserve exported
names, argument validation, the byte read limit, the no-body-read behavior
and the other commands. Compare the same fresh-process baseline rather
than only timing an in-process function.

## Header preview without loading training libraries

The same header parser now runs on a standard-library-only path.
Argument parsing, the catalog descriptions and CSV header checks are
unchanged. The full check and the commands that use models still load the
dependencies they need. No data cache, larger machine or validation
shortcut was used.

In a [paired run](preflight-paired.json), each command was launched ten
times from each checkout on the same machine. Each adjacent pair used the
same input; baseline-first and change-first positions were balanced.

| Command | Baseline median (ms) | New median (ms) |
| --- | ---: | ---: |
| No-op Python | 12.3 | 11.7 |
| Header, small file | 1,450.8 | 37.1 |
| Header, wide file | 1,541.1 | 36.2 |
| Full check, small file | 1,472.1 | 1,475.7 |
| Full check, wide file | 1,819.8 | 1,799.2 |

The header-only median wall time fell about 39–43× (ratio of medians);
the full-check differences do not establish a speed change. All five
output digests matched the original baseline. The new regression test
blocks every attempted import of the ML stack and verifies a valid quoted
header with invalid bytes in the body. Help and catalog text also matched
byte for byte, and all 62 product tests passed.

From the changed checkout, compare against a separate unchanged checkout
of commit `7f34bb2e02c10415be050b6a4b91c9306cbf14b3`:

```sh
PYTHONNOUSERSITE=1 python benchmarks/local-workflow/profile_preflight.py \
  --compare /path/to/unchanged/checkout
```

### Verify the wheel, not the checkout

From the repository with TrialPlot installed in a separate environment:

```sh
python -I scripts/smoke_installed.py --header-only
python -I scripts/smoke_installed.py
```

The first command runs the installed CLI in a fresh working directory with
Python-level socket calls blocked. It verifies a quoted header above an
invalid UTF-8 body, incompatible-argument refusal, and no file changes.
The second also exercises the approved local draft through training,
export, prediction and review. The block is a regression guard, not a
network sandbox.

Verified on Linux/CPython 3.13.5 using a locally built wheel, installed
offline into two fresh environments. The preview-only environment had
no NumPy, scikit-learn, Joblib, or threadpoolctl installed; both the
isolated module and installed console command previewed a header. The
normal environment used scikit-learn 1.8.0 and verified the complete
bundle plus predictions on two review examples. This is packaging
evidence, not a recommendation to omit dependencies for normal use or
a cross-platform compatibility claim.

## Full check: faster exact grouping is not yet a faster product

Candidate: on the existing finite float64 path, use fixed-width row bytes
after the existing signed-zero normalization. Insertion order retains the
first occurrence for each row; it also lets one validation pass keep label
conflicts ahead of group conflicts. Typed inputs are outside this probe.
The original path sorts row keys and reconstructs first indices.
For tested finite inputs (including signed zero, subnormals and non-C
layout), both return identical row bytes and first indices. No tolerance,
quantization, cache or changed split is involved.

[Kernel observations](canonical-kernel-paired.json), 24 in-process rounds per
shape, alternating order. Input copies are made before timing. The memory
column is peak traced allocation during the operator, excluding the
pre-existing input, measured separately; it is not process RSS.

| Rows × columns (distinct rows) | Sort median → bytes median | Peak traced MiB |
| --- | ---: | ---: |
| 16,000 × 64 (16,000) | 33.74 → 7.05 ms | 23.95 → 9.56 |
| 16,000 × 64 (128) | 85.79 → 6.17 ms | 16.08 → 0.98 |
| 50,000 × 2 (50,000) | 33.80 → 17.05 ms | 3.86 → 7.33 |
| 2,000 × 2,048 (2,000) | 138.03 → 15.12 ms | 94.36 → 31.46 |

The narrow, all-unique case pays for dictionary objects. The wide fresh CLI
check showed no dependable gain: median of paired savings **35 ms**,
candidate faster in **6/10** pairs; small check was faster in **5/10** pairs.
The medians of the separate wide samples were 2,037 and 1,924 ms, with
individual paired savings spanning −259 to +382 ms. All five stdout
fingerprints agreed in the [paired CLI run](canonical-preflight-paired.json).
That CLI session overlapped a separate short profiling run; its noisy
results are exploratory. The kernel table was measured separately after
the CLI run. Linux, CPython 3.12.16, NumPy 2.3.5, scikit-learn 1.8.0,
one-thread math libraries.

**Keep the product unchanged.** A specialized wide-input path could be
worth revisiting, but the narrow memory tradeoff and absent reliable
fresh-process gain do not justify switching the default. Nothing here
changes the CSV parser, grouping warnings or released code.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  python benchmarks/local-workflow/profile_canonical_rows.py
python -m unittest discover -s benchmarks/local-workflow -q
```

To rerun the full-process comparison, apply
[the prototype](canonical-bytes-prototype.diff) with
`git apply --unidiff-zero` in a disposable checkout and use the existing
`profile_preflight.py --compare` against an untouched checkout of
`a40700ed42b7b4df532d0db15f25562df3ef9868`.

## Where the full-check time goes

An [instrumented fresh-process run](preflight-attribution.json) measured the
existing implementation, not the byte-row prototype. Eight processes per
fixture alternated the first fixture. Coarse function timers separate CSV
reading/validation, exact grouping, the remaining split work, and
feature checks. Importing the CLI and then preloading its usual core
makes startup separately observable; the normal CLI still parses the same
arguments and performs all checks. Every fixture and stdout digest exactly
matched the paired uninstrumented run above.

| Stage | Small median (ms) | Wide median (ms) |
| --- | ---: | ---: |
| Whole instrumented process | 1,953.2 | 2,197.1 |
| Core import | 1,528.2 | 1,455.7 |
| Parse and validate CSV | 0.3 | 344.5 |
| Exact grouping | 0.3 | 26.9 |
| Remaining split | 2.1 | 10.8 |
| Other checks | 0.1 | 9.5 |

The median of the within-run core-import shares was **79.4%** for small and
**64.9%** for wide. The part with the promising exact grouping kernel was
around one percent of wide wall time. Even removing all of it would not
transform first-click latency. Work on the import boundary first; for wide
files, parsing is the next larger target. A separate `-X importtime`
sample attributed 1.021 s cumulative to the first scikit-learn import,
plus 0.112 s to datasets and 0.099 s to ensemble imports under the core.
These are a traced dependency tree, not independent savings estimates:
the full preflight legitimately needs the current splitter, so moving
estimator imports alone cannot remove all of scikit-learn's startup cost.

```sh
python benchmarks/local-workflow/attribute_preflight.py
```

Linux CPU, CPython 3.12.16, NumPy 2.3.5, scikit-learn 1.8.0,
one-thread math libraries as above. These are illustrative attribution
runs, not latency targets. The wrapper preloads modules rather than
reproducing the exact import order of the plain CLI, there is shared
machine noise, and medians of individual spans need not sum to the median
wall time. Product code and behavior are unchanged.

### Defer training-only imports

The full check still uses the same parser, exact deduplication, splitters
and warnings. Built-in dataset loaders now load only for a catalog run,
and estimator imports move to fitting. A fresh CLI regression test refuses
imports of scikit-learn's `datasets` and `ensemble` modules while checking
a real example CSV. Some other estimator modules are still transitive
dependencies of the retained splitter/metrics stack.

In the [paired run](preflight-training-imports-paired.json), the small
full check took 1,991 → 1,708 ms and the wide check 2,362 → 2,190 ms
(medians of separate samples). Median savings **within pairs** were 136 ms
and 111 ms, with improvements in 7/10 and 8/10 pairs, respectively.
Every stdout digest matched, including the unchanged fast header path.
These are local shared-machine observations, not a guarantee or a claim
about model fit time. No caches or extra hardware.

Reproduce with `profile_preflight.py --compare` against an untouched
checkout of `3724d829c544cd22cb7470cadd4759d094b0c8f1`.

With a fixed 40-label budget and seed 17, all three local catalog runs
(digits, wine and breast cancer) produced byte-identical saved models,
manifests and split files versus the unchanged checkout. Reports matched
after removing measured durations. This comparison used the installed
scikit-learn 1.8.0, not a cross-version trial.

## Parcel handoff: matching column names cannot check units

```sh
python benchmarks/local-workflow/parcel_unit_handoff.py
```

Train one fixed local logistic model with the existing fictional parcel
fixture (16 acquired labels, seed 17). Use the same 12 comparison examples
in all three versions; none has a measurement vector in the training CSV.
Keep the expected routing labels separate from the files sent to prediction.
Only the two numeric columns change. The simulated millimeter export
multiplies both by ten but mistakenly keeps the existing headers. In the
third version, the demo explicitly converts the known millimeter values
back to centimeters before passing them to the unchanged model.

| Prediction file | Input check | Standard / oversize calls | Correct |
| --- | --- | ---: | ---: |
| Original centimeters | Passed | 7 / 5 | 7 / 12 |
| Millimeters with the same header | Passed | 0 / 12 | 6 / 12 |
| Explicitly converted back | Passed | 7 / 5 | 7 / 12 |

The aggregate accuracy barely moved, but **seven individual answers
changed**. The input check confirms schema and value types, not measurement
units. The conversion recovered every original prediction but did not
make the model more accurate. Neither real parcel accuracy nor an automatic
unit check is established. Compare the
[static handoff design](../../docs/design/same-columns-different-units-mobile-zh.svg).
[Aggregate output](parcel-unit-handoff.json) matched byte for byte in two
single-thread runs with scikit-learn 1.8.0.

## 中文 CSV：另存格式后，先重看草稿

[重跑脚本](chinese_csv_handoff.py)用 48 条虚构包裹记录、12 个批次，
涵盖中文目标和答案，以及含逗号、换行的带引号材质名称。先写 UTF‑8/LF，
再写 UTF‑8 BOM/CRLF。原草稿发现字节变了，在训练前拒绝执行；
给两种文件分别确认草稿后，批次分法（训练池 6、验证 3、最终检查 3）
和导出的模型指纹一致，两条新记录的回答也一样。

复跑只把模型和清单拷到第二个本地目录，用副本进行核对和预测，没拷原始表。
[结果记录](chinese-csv-handoff.json)中的两个回答都是「普通」；这验证的是
读取与交接，不是准确性。是在同一 Linux 环境中用虚构数据实测，
没有在 Excel、Windows 或另一台电脑上验证。一次复跑用 Python 审计钩子
拒绝连接和 DNS 查询；不是操作系统级网络隔离。

```sh
python benchmarks/local-workflow/chinese_csv_handoff.py
```

## Flat numeric parsing: lower peak memory in a prototype

Replace the intermediate list of lists of boxed Python floats with a
contiguous `array('d')` and a NumPy view. The same CSV reader, `float`
conversion, shape checks and finite-value check still run; the mixed
numeric/categorical path is unchanged. This is an executable
[prototype patch](flat-numeric-parser.diff), **not** a product change.

Ten adjacent pairs per fixture, exactly five in each order. Both
versions share deterministic CSV bytes, including decimals, negative
zero and the smallest positive float64 subnormal. All 40 processes
matched the parsed float bytes, label bytes, columns and canonicalized
full-check reports. Eight separate boundary cases agreed on results
or exact errors, including empty data and multiline invalid cells.
All 86 product tests passed with the prototype applied.

| Fixture | Parser median (ms) | Parser high-water RSS (MiB, median) | Subsequent full-check function median (ms) |
| --- | ---: | ---: | ---: |
| 49,999 × 8 numeric inputs | 194.3 → 163.5 | 146.1 → 125.7 | 338.8 → 225.1 |
| 16,000 × 64 numeric inputs | 453.6 → 313.8 | 171.6 → 130.5 | 449.5 → 350.3 |

Peak RSS includes imports and allocations before the first report, not
just the numeric array. Each fresh process imports the stack, parses
once, hashes the output, then times a **second** read through
`check_csv`; the latter is not a fresh CLI invocation. The paired
median first-parse savings were 27.8 ms and 119.8 ms; first parse
was faster in 8/10 and 9/10 pairs. Both RSS reductions held in 10/10
pairs. Linux x86-64, AMD EPYC 9V74, CPython 3.12.16, NumPy 2.3.5,
scikit-learn 1.8.0, one math thread. This synthetic run does not
establish an end-to-end product speedup or a cross-platform gain.

[Measurements and fixture/report digests](flat-numeric-parser-paired.json).
To recreate from two clean copies of the measured baseline
`1f362a1bd0b3a53a7a6b4d3dcb79bdd819a173c5`, apply the patch to
the candidate copy only. Run from the branch containing the script:

```sh
git -C /path/to/candidate apply /absolute/path/to/flat-numeric-parser.diff
python benchmarks/local-workflow/profile_flat_numeric_parser.py \
  /path/to/unchanged /path/to/candidate
```

Before adopting, isolate the real CLI cold start and exercise a
representative numeric workload and memory-capped setup.

### Fresh CLI follow-up: lower memory, no blanket speedup

In a separate paired run we launched the public `check-csv` command
directly, once per process with no earlier parse. The workload adds all
1,797 real Digits records (64 pixel inputs) to the invented 32-row
parcel fixture and a generated 16,000 × 64 numeric table. The wide
table here is a different deterministic workload from the earlier
parser test. Every stdout matched byte-for-byte within its workload
across ten pairs, with five baseline-first and five candidate-first.

| Workload | Whole command median (ms), old → flat | Median paired time saved (ms) | Flat faster | Median paired peak RSS saved |
| --- | ---: | ---: | ---: | ---: |
| Parcel | 2,095 → 2,163 | −84 | 2/10 | −0.1 MiB |
| Digits | 1,947 → 1,820 | +63 | 8/10 | 2.2 MiB |
| Generated wide | 2,480 → 2,358 | +115 | 8/10 | 17.7 MiB |

Peak RSS comes from the completed Linux process (`wait4`), not an
allocator profile. Digits and wide saved memory in all ten pairs.
The small-input timing was worse in this run; these samples do not
establish that the buffer itself caused the small-input gap. The
whole-command memory gain for large tables is smaller than the earlier
parse-stage reduction, and no memory cap was enforced. Keep the
prototype separate from the product pending a small-input rerun and
a constrained-memory check. This compares two local builds, not
competing products.

[Actual CLI process ledger](flat-parser-cli.json). Same platform and
package versions as above. Use the same two clean checkouts and
[patch](flat-numeric-parser.diff), with the candidate changed only
by that patch. From the branch containing the runner:

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 timeout 240s \
  python benchmarks/local-workflow/flat_parser_cli.py \
  /path/to/unchanged /path/to/candidate
```

### Address-space cap: a narrow interval where the command completes

Use the identical 16,000 × 64 wide CSV from the fresh CLI experiment,
one thread and the same two sources. Start each actual `check-csv`
command with a Linux per-process `prlimit --as` cap. This bounds
**virtual address space**, including mapped libraries and virtual
reservations; it is not an RSS cap or a general minimum RAM requirement.
No machine or system-wide setting was changed.

A one-pair exploratory grid at 160, 192, 224, 256, 288, 320 and 384 MiB
found that both completed at 384 MiB; neither completed at the lower
grid points. Both at 192 MiB timed out at the 12-second cap. Low-limit
errors that do not identify a parser or grouping allocation are
left unclassified. A follow-up examined the upper transition:

| Address-space cap | Original, 3 runs | Flat-buffer prototype, 3 runs |
| --- | --- | --- |
| 336 MiB | Parse allocation failure ×3 | Parse allocation failure ×3 |
| 352 MiB | Parse allocation failure ×3 | Grouping allocation failure ×3 |
| 368 MiB | Parse allocation failure ×3 | Completed ×3 |
| 384 MiB | Completed ×3 | Completed ×3 |

Every completion had the original CLI's exact stdout, including the
[previous wide-fixture digest](flat-parser-cli.json); no failure returned
a partial report. These results show a useful improvement at 368 MiB
on this environment and the next bottleneck at 352 MiB. They do not
establish a portable cutoff or fix the small-table timing concern.
No product default changed.

[Grid ledger](flat-parser-limit-grid.json) ·
[Repeated transition ledger](flat-parser-limit-repeat.json). Use the
same baseline and patch as the fresh CLI follow-up:

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 timeout 230s \
  python benchmarks/local-workflow/flat_parser_limit.py \
  /path/to/unchanged /path/to/candidate --caps 336 352 368 384 --repeats 3
```


### Stack parser and row-deduplication changes under the same cap

This is a four-arm comparison on the same wide CSV and the same Linux
per-process virtual-address-space limit. Build all four arms from the
same baseline (`839df44e3b375e8ddeab2e8a03ea148ea4dc6a65`).
The flat arm uses the existing numeric-buffer patch; the bytes arm
uses the existing fixed-width row-key patch; the combined arm applies
both, in that order. Three fresh processes per cell, with rotating arm
order and alternating cap order.

| Cap | Original | Flat parser | Row byte keys | Combined |
| --- | --- | --- | --- | --- |
| 336 MiB | parse allocation failure ×3 | parse allocation failure ×3 | parse allocation failure ×3 | parse allocation failure ×3 |
| 352 MiB | parse allocation failure ×3 | grouping allocation failure ×3 | parse allocation failure ×3 | completed ×3 |
| 368 MiB | parse allocation failure ×3 | completed ×3 | parse allocation failure ×3 | completed ×3 |
| 384 MiB | completed ×3 | completed ×3 | completed ×3 | completed ×3 |

At 352 MiB the combined arm was the only one to finish. The flat
parser alone moved the failure to grouping; byte keys alone never got
past parsing. At 336 MiB neither change was enough.

The input and uncapped-original output digests match the previous
probe. Every successful capped report matched that original byte for
byte, and failed runs wrote no partial report. Twelve additional
uncapped checks (three cases across four arms) matched stdout,
stderr and exit status: repeated signed zero removed exactly one row;
conflicting answers and conflicting groups still failed individually.
These are fixture-specific results, not a minimum RAM recommendation
or evidence of a speedup. Neither patch changes the product default.

[Trial and edge-control ledger](flat-parser-limit-combined.json).
To repeat, apply [the flat patch](flat-numeric-parser.diff) in the flat
and combined checkouts. Apply [the byte-key patch](canonical-bytes-prototype.diff)
with `git apply --unidiff-zero` in the bytes and combined checkouts.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 timeout 360s \
  python benchmarks/local-workflow/flat_parser_limit.py \
  /path/to/original /path/to/flat --bytes-candidate /path/to/bytes \
  --combined /path/to/both --caps 336 352 368 384 --repeats 3
```

### Train and reload with both changes

The memory-limit probe ends at preflight. This separate comparison
runs the unmodified code and the combined prototype (both patches,
same order as above) through the actual CLI: draft, run, and predict
from the reloaded model. Both builds read exactly the same CSV using
the same budget and seed. The only exclusions from equality checks
were the different destination arguments and measured total and
per-round times. Model, model manifest, split archive (including the
original-record map), and prediction stdout were compared byte for byte.

| Fixture | Labels for training | Final test examples | Rows passed to reloaded model |
| --- | ---: | ---: | ---: |
| Digits, numeric | 40 | 360 | 1,797 |
| Invented grouped numeric, saved binary rule | 20 | 16 | 65 |
| Invented grouped mixed data, quoted comma and newline | 20 | 16 | 65 |

Each of the two grouped fixtures includes one signed-zero repeat,
removed by both builds. Prediction uses the fixture inputs with
answers and group columns omitted to exercise the exported model; it
is not an independent accuracy test. All comparisons matched on two
complete replays (12 real training runs). This does not measure
training time or memory, qualify the patches for all environments, or
change a product default.

[Replay ledger](stacked-parser-replay.json). Check out
`7d4cd223577e1a1bcebe93d7fcaf98a2f7e6e3b2` twice and apply the two
patches only to the combined checkout. Run from this documentation
revision (Linux, Python 3.12.16, NumPy 2.3.5, scikit-learn 1.8.0,
Joblib 1.5.3 used in the replay):

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python benchmarks/local-workflow/stacked_parser_replay.py /path/to/original /path/to/both
```

### Fresh CLI timing with both changes

Hold the input and semantics constant and start a fresh `check-csv`
process for each observation. Use the same three files as the
flat-only follow-up, one math thread, 10 paired rounds per file, and
alternating order within pairs. All 60 exits were clean, and all three
input and stdout digests match the flat-only study exactly. This is a
different timing session and is **not** a same-session comparison
against the flat-only patch.

| Fixture | Median original → stacked wall time | Paired median time saved | Stack faster | Paired median peak RSS saved | Stack used less RSS |
| --- | ---: | ---: | ---: | ---: | ---: |
| Invented parcel, 32 rows | 1,619.1 → 1,529.3 ms | 77.0 ms | 9/10 | 0.00 MiB | 0/10 |
| Digits, 1,797 × 64 | 1,678.8 → 1,570.4 ms | 87.6 ms | 8/10 | 3.00 MiB | 10/10 |
| Invented wide table, 16,000 × 64 | 2,008.6 → 1,889.8 ms | 286.2 ms | 9/10 | 30.43 MiB | 10/10 |

Paired savings are the medians of per-round original minus stacked,
not differences of the independently computed medians. Peak RSS is
from Linux `wait4`, not the virtual address-space limit. The small
fixture showed no slowdown in this session; timings have startup
noise and can vary by machine and run. The clearest result is lower
peak RSS on the wide fixture (171.70 → 141.31 MiB, lower in all ten
pairs). This does not establish a universal latency improvement or
whether the stack is faster than either individual patch.
No product default changed.

[Raw paired ledger](stacked-parser-cli.json). Start both checkouts at
`65a53af2d755a7608b6e1f42d3a3bf034a1c8b4e`; apply the two patches only
to the combined checkout, as above. Run this documentation revision:

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python benchmarks/local-workflow/flat_parser_cli.py /path/to/original /path/to/both --arm-name combined
```

### Numeric CSV path on the trial branch

The trial branch uses a flat numeric parser and first-seen row keys
for finite numeric CSVs. The parser does not accumulate a Python float
object per cell. Row keys use little-endian float64 bytes after
normalizing signed zero; the same row is kept, and answer/group
conflicts are still errors. Mixed CSV rows keep their typed handling,
and catalog inputs still use NumPy row grouping.

The integrated code was checked against `3b40187315c3e72a8f2e9f5f6f0d9f86974d7202`
with the same 352 MiB Linux per-process virtual-address-space cap:
the wide fixture completed 3/3 (previous implementation 0/3).
Its report matched the original uncapped stdout. The
[training-and-reload probe](#train-and-reload-with-both-changes) also
compares these versions directly by using the trial branch in place
of the patched checkout. This is specific to the tested environment,
not a portable memory threshold or a claim of universal acceleration.

### Repeat on scikit-learn 1.5.2 and NumPy 1.26.4

Compare the pre-change source (`3b40187315c3e72a8f2e9f5f6f0d9f86974d7202`)
and trial-branch implementation (`d4b4bcea015337aaf619d3842b8303b30835525d`)
in one separate Linux x86-64, CPython 3.12.16 environment. Six real
fits and reloads matched between implementations for all three
fixtures, including raw model, manifest, split archive and prediction
stdout. The [older-environment ledger](stacked-parser-replay-sklearn152.json)
uses the same input bytes as the [1.8.0 ledger](stacked-parser-replay.json).

This is an **in-environment** equivalence result, not a promise of
the same training output across dependency versions. Comparing the two
environments, the grouped split archives differed, and the numeric
grouped fixture's prediction stdout differed as well. Several
dependency versions changed, so the comparison does not assign this
to a specific library. No model was loaded across environments.

Use a fresh environment for this reproduction; the pinned old
versions are test inputs, not install recommendations.

```sh
python3.12 -m venv replay-env
replay-env/bin/python -m pip install --only-binary=:all: \
  'numpy==1.26.4' 'scipy==1.13.1' 'scikit-learn==1.5.2' \
  'joblib==1.4.2' 'threadpoolctl==3.5.0'
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  replay-env/bin/python benchmarks/local-workflow/stacked_parser_replay.py \
  /path/to/pre-change /path/to/integrated
```

### A version change can move held-out examples without changing counts

Isolate the scikit-learn change on CPython 3.12.16/Linux x86-64: keep
NumPy 1.26.4, SciPy 1.13.1, Joblib 1.4.2 and threadpoolctl 3.5.0
fixed, and compare scikit-learn 1.5.2 with 1.8.0 in fresh processes.
Use the same TrialPlot source (`53e3a8c517e25d94f8f7f7a9a76e0ff8ffda5d7b`),
CSV bytes and 16 seeds (17–32), no fitting or scoring.

| Fixture | Same sizes | Same ordered split | Same final test membership |
| --- | ---: | ---: | ---: |
| Numeric, ignoring the group column | 16/16 | 16/16 | 16/16 |
| Numeric, keeping groups together | 16/16 | 0/16 | 0/16 |
| Mixed, keeping groups together | 16/16 | 0/16 | 0/16 |

The last column compares membership without order, so this is not
just a different ordering of the same records. Both grouped fixtures
use the same invented group and answer structure; they are not
independent dataset families. The installed group splitters handle
shuffled group IDs differently. This shows that changing just the
scikit-learn distribution is sufficient on this fixture; it neither
establishes the frequency on user data nor ranks the splitters.
Checking a new draft in the new environment is preferable to
silently treating equal counts as the same review.

[Score-free ledger](split-version-probe.json); two runs produced identical
bytes. In two fresh environments install the pinned dependencies above,
one with `scikit-learn==1.5.2` and the other with `scikit-learn==1.8.0`,
then run from this checkout:

```sh
python benchmarks/local-workflow/split_version_probe.py /path/to/old/bin/python /path/to/new/bin/python
```

### Invalid plan feedback before importing training code

Measured 12 paired fresh processes on Linux, CPython 3.12.16, with BLAS
and OpenMP thread counts pinned to one. Each tries the same plan
`{"dataset":"digits","strategy":"critic","strategy":"random"}` via
`python -m agentic_automl run --goal test --plan bad.json --output unused`,
before vs after moving the training imports behind validation. Each pair
runs both variants in shuffled order (seed 433). Wall time runs from
before subprocess launch to process exit, and Linux `wait4` records the
child's peak RSS. Both versions returned code 2 with the exact same error
and no output directory on every run.

[Paired observations](rejected-plan-startup.json): median startup
2,223 → 49 ms and median peak RSS 122 → 11.5 MiB. This is a single machine,
a small invalid plan, and no training. The change is faster feedback,
not a fitter or inference speedup.

### Installed categorical CSV round-trip

The full installed smoke test now also drafts the fictional Chinese
art-materials table, trains only after replaying that draft, verifies the
bundle's input schema, and checks the supplied prediction file. That
file contains paperboard and cork; only record 2 uses a category missing
from the fitted vocabulary. Enabling the diagnostic preserves both
predictions and the saved model bytes.

Verified from a local wheel in two separate Linux x86-64 / CPython 3.12.16
environments with scikit-learn 1.5.2 and 1.8.0 (NumPy 1.26.4, Joblib 1.4.2
in both). Each environment trained and reloaded its own model. Each
command ran with checkout imports excluded from the CLI and Python socket
operations denied by the smoke harness. This does not assert compatible
model files across releases or test the accuracy of either prediction.

### A held-out score can still use tomorrow's answer

In a fictional workflow, a length is known at the packing desk, but
a status is written only after inspection. Make the answer independent
of length by shuffling a balanced answer list; assign two different
repeated statuses to each answer. This is an intentional test of
leakage through feature timing, not a real data distribution.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=. \
  python benchmarks/local-workflow/after_review_codes.py
```

For each of five fixed seeds, train a logistic model twice, with and
without the later status. Verify that the 64 training examples, all
validation examples and 32 held-out examples have exactly the same
original record indices in both arms. With the later status, all five
held-out scores are **100%** balanced accuracy. With length alone, scores
range from **43.75% to 59.38%**, mean **52.5%**. The preflight flags only the
status column, and the two runs produce identical [ledgers](after-review-codes.json)
on Linux with scikit-learn 1.8.0.

The higher score cannot be used at the packing desk because that input
does not exist yet. A split cannot fix when a field is recorded. This
demonstrates a failure mode, not how common it is; removing a field
requires the owner's knowledge of the task, not just a statistical flag.

#### The same warning can miss an imperfect proxy

The exact-lookup check does not establish when an input exists. In a
second synthetic run, 16 of 160 records (eight per answer) intentionally
get a later status from the other answer's code family. Status still
arrives after the packing decision. With status, mean held-out balanced
accuracy is **91.875%** (87.5–96.875% across five runs); with length alone
it is **52.5%**, unchanged. Each pair still uses identical training,
validation, and test record IDs. The exact lookup warning is absent in
all five status preflights. This is a constructed limitation, not a
measured false-negative rate and not a reason to auto-remove correlated
fields: ask when the field is available, even when no warning appears.

```bash
PYTHONPATH=. python benchmarks/local-workflow/after_review_codes.py --with-exceptions
```

[Recorded exception run](after-review-codes-exceptions.json). Two
replays matched byte for byte; the original run also reproduced its
prior JSON byte for byte. No product heuristic or default changed.

### A package code is a name, not necessarily a quantity

In this fictional routing task, tubes always go to special handling.
The other two packages go to regular handling. Only the names change:
all six assignments of 1/2/3 to the three package types are tested on each
of three seeds. Each seed uses the same source records for fitting,
validation and evaluation across every assignment and both readings.
The only other input is an independent, unique length. Each fit uses
72 records; each final check uses 36. Both arms fit a single logistic
model after the same random sample selection, with either numeric or
categorical handling of the code.

When tubes have the middle code (six runs), numeric scores **50%**
balanced accuracy, versus **100%** categorical. When tubes have an
endpoint code (12 runs), both score **100%**. The categorical model
separates each seen type independently; for this fixture, one numeric
coefficient can't separate just the middle code. This is a constructed
effect of recoding, not an accuracy forecast, unseen-category test or
comparison across learner families. Keep quantities numeric when the
order matters. Ask what an ambiguous number means rather than converting
it from a lookup rule or replacing the user's draft.

```bash
PYTHONPATH=. python benchmarks/local-workflow/parcel_code_roles.py
```

[Recorded run](parcel-code-roles.json). Two runs reproduced it byte for
byte on the same environment. No product defaults changed.

### Take a simple model outside its training environment

[Portable linear probe](portable_linear_probe.py) trains the fictional
parcel example with one numeric binary logistic estimator. It copies
the fitted means, scales, weights, intercept and labels into JSON.
A separate standard-library-only process (`python -I -S`) reads this
JSON and the input table, not the joblib file. This is an experiment
with internally generated files, not a portable export format or
a general-purpose loader for received models.

| Inputs, same model | Label differences |
| --- | ---: |
| Tutorial held-back examples | 0 / 7 |
| Random lengths and widths in [1, 40] | 0 / 4,096 |
| Synthetic points at or one representable step around the computed boundary | 3 / 120 |

The prototype JSON was 215 bytes, versus 1,532 bytes for this fixture's
joblib file (which stores more metadata). These are not equivalent
formats or a compression benchmark. The boundary failures rule out
calling the prediction behavior exact: the two paths can round a
nearly-zero margin differently. No products, defaults, accuracy claims
or external compatibility guarantees changed. Trees, multiclass,
categorical inputs, optional decision thresholds and probabilities
were not tested.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=. \
  python benchmarks/local-workflow/portable_linear_probe.py
```

Two runs on the same environment produced the same
[recorded result](portable-linear-probe.json).

### Leave the closest calls unanswered

[Margin probe](portable_margin_probe.py) uses the same fitted parcel model
and points, but gives a label only if a conservative rounding interval
entirely misses zero. It compares against the existing library on this
machine; it is not a new exporter or runnable production prediction rule.

| Inputs | Answered | Left unanswered | Differences among answers |
| --- | ---: | ---: | ---: |
| Tutorial held-back examples | 7 | 0 | 0 |
| Ordinary synthetic points | 4,096 | 0 | 0 |
| Constructed boundary points | 14 | 106 | 0 |

The original reader returned labels for all 120 boundary points and
disagreed on three. The guarded probe left those points unanswered rather
than claiming it recovered the original answers. All standard-library-only
reader measurements are for the previous path; the guard itself runs in
the comparison process and uses exact rational arithmetic, not a timed
inference kernel.

The bound assumes round-to-nearest binary64, no flush-to-zero,
bounded input and coefficients, and the two-feature arithmetic shown in
the probe (standardize each feature, take the dot product, then add bias).
Each term can encounter up to five roundings. The bound multiplies the
sum of the magnitudes of the unrounded terms by six unit roundoffs and
adds a separate allowance for subnormal absolute error. This does not
establish an equivalence guarantee for other BLAS implementations,
models, input conversions or arithmetic policies.

```sh
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python benchmarks/local-workflow/portable_margin_probe.py
```

[Recorded run](portable-margin-probe.json). Two replays matched byte for
byte, and the original unguarded result file still reproduces unchanged.

### The mix of examples can change which answer looks better

[Batch-mix probe](batch_mix_probe.py) fits one logistic learner on
fictional lengths and counts its correct answers in a separate synthetic
test set: 804/1,024 ordinary packages and 796/1,024 oversize packages.
It then reweights those same per-class outcomes, without fitting again
or pretending the hypothetical batches are new observations.

| Assumed oversize share | Fitted model, weighted accuracy | Always say “ordinary” | Expected oversize misses per 1,000, fitted model |
| ---: | ---: | ---: | ---: |
| 10% | 78.44% | 90% | 22.3 |
| 50% | 78.13% | 50% | 111.3 |
| 90% | 77.81% | 10% | 200.4 |

The shortcut wins on overall accuracy at 10%, but misses **every**
oversize package. The learner's oversize recall (796/1,024) and
balanced accuracy (78.125%, the mean of the two per-class recalls)
stay the same across the reweightings. The projected count of misses
does not. This deliberately changes only the mix, assumes each class's
error rate holds, and says nothing about real parcels or a change in
what packages within a class look like.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python benchmarks/local-workflow/batch_mix_probe.py
```

[Recorded run](batch-mix-probe.json). Two local replays matched.

### Five review slots when eight examples share the top score

The [30-example paper fixture](../../docs/design/README.md#capacity-or-preference--desktop)
has eight top-scored parcels, including three damaged and five ordinary.
A single inclusive cutoff either sends all eight or sends none before
considering lower scores. No whole-score-group rule can both send at
most five and miss at most seven of the ten damaged parcels.

A quota can fill exactly five slots, but must break that tie. The
[exhaustive fixture check](tied_capacity_probe.py) counts **56** distinct
five-parcel subsets of the tied eight: **10** miss seven damaged parcels,
**30** miss eight, **15** miss nine, and **1** misses all ten. All respect
the workload cap; only 10 respect the miss cap as well. No tie-breaking
method was selected or learned. The enumeration can see the fixture
answers to count possibilities; a real decision cannot use those
answers. A uniform draw would meet both conditions 10 times out of 56
in this specific fictional batch, not in future data. File order is
not a meaningful basis for which member of a tie to recheck.

```sh
python benchmarks/local-workflow/tied_capacity_probe.py
```

[Recorded run](tied-capacity-probe.json). Two runs match, and the
distribution also follows from the independent binomial counts.
No product setting, rule or deployed interface changed.

The cutoff solver now has an **internal** validation option for total
flags, counted in addition to the existing miss and false-alarm limits.
The fixture test sets the total cap to eight and gets the threshold that
keeps all eight tied top scores; setting it to five rejects all cutoffs
under the same miss limit. A zero-slot cap may return the flag-none
rule if no miss limit forbids it. An exhaustive oracle checks 1,024
deterministic small cases plus the preceding two-limit checks. This
pass does not expose the option in the CLI or enforce a future batch's
workload. No tie is split or label used to choose within a tie.

### Earlier batches and future batches answer different questions

`python benchmarks/local-workflow/batch_shift_probe.py` reproduces the
[synthetic check](batch-shift-probe.json). Each check uses 128 fit and 64
held-out observations, 32 checks per class, the same fixed rule family
and no identical predictor values. The rule learns only which side of
zero usually indicates which class. When the relationship reverses in
the last two batches, sampling from every batch returns 48/64 correct
(75% balanced accuracy); fitting on earlier batches and checking only
those two later batches returns 0/64. With a stable relationship both
return 64/64. The results are deterministic.

No train/check row is shared. The mixed result answers a different
question: six of its eight checked batches still follow the old rule.
It is not evidence that the model works on a new batch, or that a
particular train/test ratio fixes drift. This is an intentional stress
case, not a measured failure rate. The product's local CSV split did
not change and does not promise a time-based test.

To try that question with the actual local tool, run
`python benchmarks/local-workflow/later_batch_review.py`.
This is a separate replay from the fixed-orientation probe above.
TrialPlot trains logistic regression with 64 labels from an earlier
128-row CSV; its 26-row holdback gives balanced accuracy 1.0. Only
after the export does the fixture write its two later review tables.
The same saved model gets 64/64 when the fictional rule stays the same
and 0/64 when the expected labels reverse on the same new measurements.
Each call to `check-model` leaves all four export files byte-identical.
[Two runs returned identical aggregate results](later-batch-review.json)
on scikit-learn 1.8.0. In a real trial, keep later examples in their own
file and collect their expected answers independently. The CLI does
not infer time order from row position, and this replay does not
estimate the effect of real-world changes.

Add `--fixed-baseline` to compare against the preselected answer `0`,
without changing the fit or either set of checks. In the
[paired output](later-batch-fixed-answer.json), the fixed answer is
right on 32/64 in both balanced batches. With the stable rule, the
model gets those 32 plus the other 32. With the reverse rule, the
model gets none and only the fixed answer gets 32. Both replays
matched exactly and none of the four bundle files changed. This
shows why a plain fallback is a useful comparison, not why it
should be adopted after seeing the same answers.

## From unanswered candidate table to a separately checked model

`python benchmarks/local-workflow/answer_to_model.py` is a fully
local replay using **invented parcel measurements**, not a real
customer study or an agent leaderboard. Nothing in the example
depends on user data or a paid model.

The script fixes 108 candidate measurements and 24 distinct review
measurements before any labeling. All answers start blank. It runs
`check-review-separation` against the entire pool, `plan-labels` with
budget 60 and representative selection, a simulated human answering
only those 60 requested rows with an invented fixed routing rule,
`check-label-answers` and explicit `export-label-answers`. The other
48 candidate answers stay blank. It then drafts and runs the ordinary
local trial on the exported subset, with training budget 32. Once
the model is exported, it creates the review answer file from the
previously fixed review measurements and checks the saved model with
the prechosen constant answer "standard" as a simple control.

The label ledger matters: 60 acquired answers, 32 counted training
labels, 12 internal validation rows, 12 internal holdback rows, and
four acquired answers outside these counted uses. This does *not*
assert that those four labels were never read: the underlying local
workflow uses labels in forming its stratified split. The 24 later
review labels bring total simulated annotation effort to **84**.
The internal holdback is drawn from the deliberately selected subset,
not a random sample of the full candidate population. The review
measurements were fixed separately and never included in the fit
command, but the script is not OS-level isolation or evidence for
real-world independence.

Two final runs returned identical [results](answer-to-model.json),
including model fingerprint. Internal balanced accuracy was 87.5%
on 12 holdback examples. On 24 separate review examples, the saved
model matched 22/24; the fixed answer matched 9/24. Both were right
on 7, only the model on 15, only the fixed answer on 2, and neither
on 0. All four model-bundle files retained their exact bytes after
review. The replay uses the source package with Python socket events
blocked; it does not change the product, replace a proper sealed
test suite, or establish that representative labeling outperforms
another acquisition policy.

## Scientific candidate handoff on actual archived measurements

The [HTRU2 first-batch study](../active-learning/HTRU2-FIRST-BATCH.md)
used a common simple classifier to evaluate four selection methods.
This follow-up uses the **actual TrialPlot local commands**, including
their training-readiness rules, not that simpler classifier.
It reuses development fold 0 (14,318 candidates and 3,580 review
rows) from the same public UCI HTRU2 archive, with prescribed seed
801, 60 acquired answers and 32 training labels per arm. The
recorded labels stand in for expert responses; the software does
not observe a new sky survey or collect human annotations. Source
citation, licence, pin and limitations are in the linked study.

Both arms start from the same eight numeric measurement columns and
blank answer column. Only their suggested records receive the archived
0/1 labels. Their full copies are checked and their 60 answered rows
separately exported. The result is not just a classifier score:

| First batch | Acquired positive / negative | Local training outcome |
| --- | ---: | --- |
| Uniform | 6 / 54 | Refused before training; one answer category had fewer than 8 unique examples |
| Representative | 18 / 42 | Model exported |

The uniform arm spent its full annotation allowance, not zero.
The readiness error says at least two additional distinct examples
of the scarce category are needed to clear that check; it does not
promise that two random requests would contain them or that a later
model will work. No retry, resampling, automatic additional acquisition
or change of the requirement was performed. The labeled subset is still
available during the replay. There is no uniform model and thus
**no uniform-vs-representative matched model-score comparison**.

The successful arm has 32 counted training labels, 12 internal
model selection examples and 12 internal holdback examples; four
acquired labels fall outside those counts and may still be used
in forming the split. Its internal balanced accuracy was 100% on
only 12 examples. The same model was subsequently checked on the
previously fixed 3,580 development measurements:

- 256/328 documented positive candidates flagged (78.05% recall),
  72 missed.
- 3,210/3,252 negatives correctly rejected (98.71% specificity),
  42 falsely flagged.
- 3,466/3,580 matches vs 3,252/3,580 for always answering negative.
  The latter never finds a positive. Mean of the two class recalls:
  88.38% vs 50% for the constant answer.

The selector never receives the review outcomes. The replay writes the
review answer CSV after the two fixed-budget attempts have resolved,
checks its fingerprint and absence of exact measurement overlaps against
the entire candidate pool, then scores without changing the exported
bundle. It is a scripted boundary, not access-control isolation.
The original public archive is visible to the evaluator, and grouping
by physical source is not possible from these columns.

Both methods requested 60 distinct recorded labels, with no overlap
between the requested records. Counting the reused development review
once, this experiment consumed 120 + 3,580 = **3,700** distinct recorded
answers, not 32 actual annotations; the costs of real observation
and expert labeling remain unmeasured. A deployed workflow would
need an appropriate separately agreed review budget and sample plan.

To reproduce, obtain the pinned archive as documented in the earlier
study, then run:

```sh
python benchmarks/local-workflow/htru2_model_handoff.py /tmp/htru2.zip
```

Two final runs gave byte-identical
[results](htru2-model-handoff.json), including the selected record
lists, model fingerprint, readiness refusal and review counts.
CLI subprocesses deny Python socket events, not all OS network
access. This Linux source-package demonstration is one reused
development fold and seed; it is not an independent study,
agent score, human usability result, or SOTA claim.
