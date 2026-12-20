# OpenML task 3 fold 0: bounded local planning A/B (development only)

Before scoring, freeze: official SHA-pinned data and fold; existing inner split seed
43; LogisticRegression and ExtraTrees exactly as in fixed pilot; candidate
validation balanced accuracies and split sizes formatted identically in both
prompts. Only treatment is the decision brief. Both choose one fixed learner
through a strict JSON response, no generated code, tools, repair, or feedback.
Scores for this fold were previously used as development evidence; not sealed.

Primary endpoint: scaffold minus bare official fold balanced accuracy, with
missing or invalid response scored zero in its arm. No timing comparison
or inference-speed claim; deterministic replay in reversed order only checks
choice stability. Two fresh model processes per arm (AB then BA), identical model,
backend, sampling, context, 40 generated-token cap and 30-second deadline.
Only AB counts for primary endpoint; reversed order is reproducibility.
Report choices, raw outputs, caps, termination, commits and test score.
Test partition is parsed only after both arms complete and valid candidates
are serialized/hash-committed. Candidate selection is closed enum, not agent
tool use. This cannot establish SOTA, general agent performance, or superiority
from one nonblind development fold. No externally hosted model.

Place `local_planning_ab.py` beside `openml_task3_pilot.py` from the development
pilot patch. Run `python local_planning_ab.py --help`. Supply the SHA-verified
Qwen2.5-0.5B-Instruct Q4_K_M GGUF revision
9217f5db79a29953eb74d5343926648285ec7e67 and the SHA-verified official CPU
llama.cpp b13504 archive (digests in code), extracted to a separate local cache.
The run stores no raw dataset rows or serialized models in the report.

## Recorded outcome

Both primary arms chose ExtraTrees and attained **99.047%** balanced accuracy
on the same 320 test rows (difference **0.000 percentage points**).
Reversing the order produced the same choices; repeating the complete run
produced identical result JSON. The prompt used 141 tokens in the scaffold
arm and 140 in the bare arm; the backend reported six evaluation runs per
request. The scaffold specifies a score comparison that a deterministic
argmax can already perform; this is a check of the evaluation plumbing,
not evidence that either prompt adds value or that prompt framing never helps.

Reproduce on Linux x86-64 with Python dependencies as listed in the
[fixed pilot](OPENML-TASK3-PILOT.md). Download the CPU Ubuntu x64 archive from
[llama.cpp b13504](https://github.com/ggml-org/llama.cpp/releases/tag/b13504)
and the Q4_K_M file from the
[pinned official Qwen checkpoint](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/tree/9217f5db79a29953eb74d5343926648285ec7e67).
Extract the archive into a clean directory and use its own executable and
bundled libraries. The harness validates the archive, checkpoint and
executable hashes; it does not authenticate an arbitrary library directory.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python benchmarks/agentic/local_planning_ab.py \
  --data kr-vs-kp.arff --split Task_3_splits.arff \
  --cli llama-b13504/llama-completion --model qwen2.5-0.5b-instruct-q4_k_m.gguf \
  --archive llama-b13504-bin-ubuntu-x64.tar.gz
```

See [recorded JSON](development-ab.json). No dataset rows, weights or
model binaries are included. The trusted local process gets only the public
task summary and validation numbers in its prompt; this is not OS isolation.

The regression suite checks that all four planner requests precede any test
parsing, altered selected artifact bytes prevent testing, and replay choices
cannot rescue invalid primary choices. Each selected artifact is loaded from
the same verified byte snapshot; external sandboxing is not implied.

## Second development task: Car Evaluation

Using the [predeclared Car extension and pinned official split](openml-candidates/README.md#second-development-dataset-car-evaluation),
replace the two chess inputs with the Car files and add `--task car`:

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python benchmarks/agentic/local_planning_ab.py \
  --task car --data car.arff --split splits.arff \
  --cli llama-b13504/llama-completion --model qwen2.5-0.5b-instruct-q4_k_m.gguf \
  --archive llama-b13504-bin-ubuntu-x64.tar.gz
```

Fold 0 has 1,244 fitting, 311 inner validation and 173 held-out records.
Validation balanced accuracy was 77.80% for logistic and 93.09% for
ExtraTrees. Both prompts picked ExtraTrees, including reversed-order replay:
**93.66%** held-out balanced accuracy for each primary arm, a difference
of **0.00 percentage points**. The prompts used 138 and 137 tokens and the
backend reported six evaluation runs per request. Both arms agreed with
choosing the higher validation score directly; running a model did not add
value to this specific fixed-menu decision.

Two full Car runs matched [the result JSON](development-ab-car.json)
byte for byte, and rerunning chess preserved its original result.
These two development tasks do not establish out-of-domain performance,
multi-step planning quality, or a leaderboard result.
