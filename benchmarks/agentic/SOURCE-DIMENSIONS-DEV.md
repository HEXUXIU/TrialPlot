# Public-source matching: factorized meaning did not improve the model

The previous direct finite-menu experiment matched 11/14 invented goals.
All eight supported choices were correct; three of six unsupported or
unresolved goals were incorrectly given a source. We tried moving the
catalog join out of the model: the model extracts input type, exactly
requested answer and additional constraints, and code matches only
compatible tuples. This is a **development ablation**, not a general
source search or user study.

The experimental implementation is in
`agentic_automl/source_goal_dimensions.py`, not a CLI feature or the
default source suggestion. The same 4B checkpoint (Qwen3-4B Q4_K_M,
SHA-256 `7485fe6f11af29433bc51cab58009521f205840f5b4ae3a32fa7f92e8534fdf5`),
llama.cpp b13504, fixed native non-thinking prefix and prompt seed were
used. Two modes share the extraction prompt: unrestricted JSON generation
and a fixed output grammar that allows only the listed enumerations.
The prior direct choices are archived, not re-run in this comparison.
The model still sees the original idea, not private records. Neither arm
downloads sources, fits models or confers approval.

## Results on the original fourteen contrasts

| Method | Correct | Valid JSON contract | Available goals correct | Unsupported/unresolved correctly deferred |
|---|---:|---:|---:|---:|
| Prior direct menu | 11/14 | 14/14 | 8/8 | 3/6 |
| Factorized, unrestricted | 0/14 | 0/14 | 0/8 | 0/6 |
| Factorized, fixed grammar | 5/14 | 14/14 | 2/8 | 3/6 |

Malformed output is a failure rather than a correct defer. In one direct
diagnostic of unrestricted extraction, the response put the entire goal
in the input field and multiple unrelated labels in the answer field.
With grammar, **all 14 extracted inputs were
`raisin_shape_numbers`**, including six concrete prompts and raw
photographs. This is a striking collapse of one field. Code's exact join
rejected inconsistent input/answer tuples but could not repair the
misunderstood input. The grammar arm falsely suggested a raisin source
for raw raisin photos, independent-orchard validation, and an undecided
concrete outcome. Grammar compliance is only syntactic success.

Both runs were intentionally interrupted after all 14 original cases
were completed within this checkpoint. The unrestricted run had also
completed two new paired cases (factorized 0/2), while fixed grammar had
completed none; these are included in the receipt but are not a
complete fresh comparison. No timing ranking is reported: the runs
overlapped and competed for CPU. The pattern of input collapse is
observed; whether option order, prompt construction or model
conditioning caused it remains unproven.

**Decision:** do not activate the factorized method. Keep the direct
suggestion explicitly advisory with independent review of inputs,
answer and validation requirements; show unresolved requirements to
the person rather than quietly substituting a dataset. Future probes
may change enum ordering and factorize *separate model calls*, with
matched cost and fresh contrasts, but need evidence before promotion.

## Reproduction

```sh
PYTHONPATH=. python scripts/probe_source_dimensions.py \
  --backend /path/to/llama-completion --model /path/to/Qwen3.gguf \
  --unconstrained
PYTHONPATH=. python scripts/probe_source_dimensions.py \
  --backend /path/to/llama-completion --model /path/to/Qwen3.gguf
```

All completed original and partial fresh records are preserved in
[the receipt](../../docs/results/source-dimensions-development-2026-12-25.json),
SHA-256 `1fd73b5c4d5772f8d0b39f924cad0580268952c019317ef20fc5784bb4121390`.
The full script evaluates six more fresh pairs if allowed to finish.
Three focused tests exhaustively check all 72 enum combinations, reject
malformed replies, and preserve the original goal and lack of authority.
Seven discussion and thirteen public-source/trial tests also pass.
The optional grammar path is fixed caller-owned data written to a
temporary file and cleaned up; ordinary ungrammared CLI behavior is
unchanged. No deployment or SOTA claim.
