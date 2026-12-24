# Candidate audio classification: a digit spoken by a different person

TrialPlot is about the intended answer, not forcing every problem into a
numeric table. A first bounded sound-classification research task is
recognizing the digit being spoken, **not** identifying the speaker, voice
generation, music, transcription of arbitrary speech, or a production
recognizer. No audio is played or emitted.

Source: [Free Spoken Digit Dataset v1.0.10](https://github.com/Jakobovski/free-spoken-digit-dataset/tree/d6938f9bf1545aa66d8489fc9f1385a7abd64282)
(FSDD), Jakobovski and contributors, [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).
The pinned source README identifies 3,000 English digit recordings from
six speakers at 8 kHz. It defines indices 0–4 as the official test set
and 5–49 as training. Use the latter only for development, not the
official test. This same public corpus has been used in other research;
no claim it is novel or an untouched independent source. Do not
publish original audio, derived speech recordings, extracted embeddings
or fitted weights in this trial. Retain attribution/license, and
review applicable terms before shipping any artifact.

```sh
curl -fL 'https://codeload.github.com/Jakobovski/free-spoken-digit-dataset/zip/d6938f9bf1545aa66d8489fc9f1385a7abd64282' -o fsdd.zip
python benchmarks/agentic/audit_fsdd.py fsdd.zip
```

Pinned archive SHA-256
`0d768862a67744adaa5aa2dc5ca04520dde6e64d6f124eccec882ad739ae655f`.
The archive hash covers the entire archive, but the 300 official-test
recording members are not read or decoded by this audit. Enumerate
the exact filename-derived inventory without extracting paths;
decompress only named training members. Decode bounded uncompressed
mono 8 kHz 16-bit PCM and ensure the declared frames are present.
No waveform output, resampling or speaker-demographic metadata used.

## Actual data audit

- 3,000 recording identities, 2,700 development recordings,
  exactly 450 per speaker and 45 per digit per speaker.
- All 2,700 pass the bounded PCM check. 1,149–18,262 frames
  (roughly 0.144–2.283 s). Zero constant or all-zero recordings;
  five have at least one full-scale signed PCM extreme. Extreme
  values alone are not proof of clipping.
- 2,700 distinct WAV file hashes, decoded PCM hashes, and exact affine
  keys; zero cross-speaker repeats or conflicting labels by each.
  For the affine key, subtract the first sample, divide the integer
  differences by their greatest common divisor and choose the sign so
  the first nonzero difference is positive. This identifies exactly
  affine-related samples of equal length, including inverted polarity,
  if integer differences are proportional; not approximate recoding,
  time shifts, added silence, different durations, noise or paraphrases.
  Constants are grouped by length. This is an audit, not the proposed
  feature representation.
- Six **speaker-disjoint development** folds: order speaker IDs by the
  source filename lexicographic order; for each index i, reserve speaker
  i for review, (i+1) mod 6 for validation, remaining four to fit.
  Each fold: 1,800/450/450 records, minimum category supports
  180/45/45. All role pairs have zero exact file/PCM/affine-key
  overlap. These folds reuse people across different roles, so not
  six independent sources; small corpus, no new-microphone claim.

Only aggregate counts and identity fingerprints in
[the ledger](fsdd-audit.json). No model fitted or accuracy measured.
The official test members remain undecoded, though inventory is known.
This does not establish representativeness or absence of near duplicates;
do not admit to the separate IID classification gate. A model
experiment should compare inexpensive speech feature views using
the same recorded-label budgets and separate speakers, not use
speaker IDs as inputs. Since corpus folds are narrow, any later results
will be development evidence, not general audio capability or SOTA.

Two fresh audit runs and one refactored independent replay produced
the same JSON SHA-256:
`061f1d1d41c4b85d214483e3c119709432fc0eb8bfa5b157990856d22ed03207`.
Tests include integer-affine key behavior, invalid WAV, exact inventory,
and read-spy proof official-test members were not read. No audio or
model artifacts committed.

Follow-up: [matched-budget speaker-disjoint feature experiment](FSDD-VIEWS.md)
uses this audited development subset. It remains exploratory.
