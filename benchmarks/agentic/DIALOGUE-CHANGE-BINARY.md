# Detecting a revised goal separately from conversation state

Follow-up to [the four-state discussion diagnostic](DIALOGUE-REVISION-AB.md).
A discussion model can suggest that the person's idea has changed; it
must not actually replace or confirm their plan. The four-state classifier
missed four or five of six explicit changes. Can a smaller decision
recover those misses without creating pressure to reconsider an unchanged idea?

This is a follow-up on the **same 24 invented development dialogues**,
not a new independent holdout. No new labels or actual user messages.
The binary target is exactly whether the latest turn explicitly replaces
or corrects the previously requested output/input (six cases).
The other eighteen (pause, clarify, agree) are negative. The model sees
only the earlier and final utterances and a short binary question, not
the target. It returns one of two named grammar-constrained choices;
order alternates across cases. Same pinned 1.5B Q4_K_M model, CLI,
512-token context, 4 CPU threads, temperature0, seed43, 40-token limit.
All 24 calls run in fresh processes and replay in reverse order (48 calls).
Comparison columns for the old four-state arms map only 'revise' to
positive, based on the previously recorded first calls.

| Revision detection | Always unchanged | Four-state bare | Four-state authority | Binary |
|---|---:|---:|---:|---:|
| True revisions detected | 0/6 | 2/6 | 1/6 | 6/6 |
| Revisions missed | 6 | 4 | 5 | 0 |
| False revision suggestions | 0/18 | 0/18 | 0/18 | 8/18 |
| Correct binary classification | 18/24 | 20/24 | 19/24 | 16/24 |
| Revision precision | undefined | 100% | 100% | 42.86% |
| Input tokens, primary | 0 | 3,125 | 4,421 | 2,489 |
| Reported generation eval runs | 0 | 39 | 39 | 34 |

Binary outputs repeat 24/24 with no invalid responses (both passes).
The shorter classification detects every authored change, but also
misidentifies two pauses, two unresolved discussions, and four scope
agreements as changes. It is not a generally better classifier.
Prompt inputs fell 20.35% vs bare for this narrower task, not an
end-to-end latency result. The binary decision does not distinguish
agreement, clarification, or pause, so it cannot replace the old
four-state output.

## The tradeoff

On these cases alone, relative to the bare four-state classifier
the binary question avoids four missed revisions at the cost of
eight unnecessary revision suggestions. If a missed revision costs
more than twice a false suggestion, that error weighting favors
binary; below that threshold the bare classifier is preferred.
No human study establishes such a weighting. A notification for every
false suggestion would violate the calm-workspace requirement.

Therefore **do not promote this as the default**. The only safe use of
a model's detection would be to offer draft text for review during an
active discussion. No model result constitutes user agreement,
supersedes an active scope, grants training permission, or sends a
notification. The coordinator must preserve the explicit current
reviewed state, including a pause. The next engineering focus is an
explicit revision/supersession contract rather than repeatedly tuning
a small model against these hand-written cases.

## Reproduce

```sh
PYTHONPATH=. python benchmarks/agentic/dialogue_change_binary.py \
 --cli /path/to/llama-completion --model /path/to/qwen15b.gguf \
 --archive /path/to/llama.tar.gz
```

Case SHA-256: `221d7f0a3650c41fa2f24e99af2687612c0afa42de7ba7faa6bace6580626515`.
48-call ledger `dialogue-change-binary-results.json`, SHA-256
`4c9472a0dac69784828f3d48676f4c0f226afe68b69e8f62862798bf1739f767`.
Runtime and model fingerprints are embedded in the ledger.
All 189 agentic tests passed. No change to product behavior, no trained
ML model produced by the discussion test, no generalization or SOTA claim.
