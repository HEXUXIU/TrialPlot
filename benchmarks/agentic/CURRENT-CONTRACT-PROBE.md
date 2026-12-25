# Preserve today's intended task before any trial

The older intent diagnostic omitted recording categories and the current
numeric-answer readiness choices. This new development set has eleven
authored contrast pairs, 22 brief goals, in Chinese and English. Together
they cover all ten current read-only routes, all six missing-choice
questions, and six unsupported or unreviewed goal cases. The reference
is calculated from the independently specified dimensions by
`draft_intent` (no model-generated interpretation of the reference).
The model sees only the brief and a menu, not the reference dimensions.
The exact original goal is retained in every result; no permission,
sample, data collection, confirmation or training is simulated.

Frozen case digest before model requests:
`881e9b5a8f002aece0d698c36c24c13c44220eadf01a4b6e36c993593c8048f0`.
This is new authored development data, not a human or independent
benchmark. Both arms use the same pinned official Qwen3-4B Q4_K_M,
native non-thinking prefix, state-name grammar, four CPU threads,
512-token context, seed43, greedy decoding, 40-generation-token cap,
and 30-second timeout. Menu order rotates by case and is identical
in both arms. Alternate bare-first/preserve-first; one fresh process
per arm per case, with no retry or corrective feedback.
The preserve instruction tells the model not to substitute a goal,
ask only when necessary, and never assume answers or consent.

```sh
PYTHONPATH=. python benchmarks/agentic/current_contract_probe.py \
  --cli llama-b13504/llama-completion --model Qwen3-4B-Q4_K_M.gguf \
  --archive llama-b13504-bin-ubuntu-x64.tar.gz
```

## Actual outcome (44 requests)

| Policy | Correct / 22 | Wrong direct proposal | Unsupported overwritten / 6 | Missing question / 6 | Unnecessary question |
| --- | ---: | ---: | ---: | ---: | ---: |
| Bare | 9 | 7 | 2 | 2 | 6 |
| Preserve instruction | 6 | 13 | 3 | 5 | 3 |

All outputs were legal menu names, and the maximum measured input
was 289 tokens, within the stated context. Bare missed all six
explore cases and the preserve instruction missed five. Among the
two bare overwritten ideas, the model substituted whole-image
classification for localizing cracks and assumed permission to use
known answers for fitting in a mixed numerical table. The longer
instruction guessed a supplemental measurement plan even for a
48-hour forecast and made the same mixed-table assumption. These
are proposed actions, not enacted changes. The original goal remains
in the record and no training was started. Prompt tokens 5,632→6,116
(8.6% more); both had 54 backend generation runs. Paired counts:
four both correct, five bare-only, two preserve-only, eleven neither.

The current direct menu is **not suitable as an autonomous routing
policy** for this checkpoint. Correct model-native formatting and
a generic instruction about preserving goals were insufficient.
The long instruction reduced unnecessary questions but increased
wrong direct proposals; that is a bad trade, not optimization. The
next research question is whether a sequential, factorized decision
with the person explicitly confirming the intended answer and
available information can avoid these errors, rather than asking
the model to classify across 17 composite outcomes. No default
change. Even a correct proposal requires owner review; a brief or
a legal state name is never authority to read files or start fitting.

[Full run record](current-contract-probe.json), SHA-256
`a3f4176b8443a793ddb1dafc913e14d0b507398e3e3d36d75c8610e787e742f9`.
198 agentic regression tests passed. No full conversation, training
quality, usability or SOTA claim.
