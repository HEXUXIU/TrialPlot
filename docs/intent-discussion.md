# Agree what a useful answer would look like

The discussion should be about the idea, not a menu of algorithms.
When the person is still thinking, do not require a file or invent
a model for them. The development branch's read-only
`draft-intent` helper keeps the original brief and records proposed
dimensions. It does **not** understand natural language or verify
that the person agreed. It is the conversation's bookkeeping,
not the discussion agent, an autonomous router, or training
permission.

For example, in a first discussion:

```sh
agentic-automl draft-intent --language zh --goal "我想用叶片照片研究斑点"
```

Without supplied dimensions it asks one relevant question:
what would a useful answer look like? No file is selected or
opened, no route is guessed. The person can answer naturally,
provide another idea, leave it undecided, or pause. Do not make
them learn command options.

Once a person has actually chosen to predict one category from
each picture, the assistant can record the proposed understanding:

```sh
agentic-automl draft-intent --language zh --goal "我想用叶片照片研究斑点" \
  --answer-kind category --input-kind image
```

This proposes the **whole-image category** workflow with
`check-image-data` as the possible next read-only step. It does
not run that command or start fitting. The original wording is
kept even if the user corrects the proposed dimensions. Review
the proposed answer and available information with the person
before preparing an approved trial. A data audit is not
permission to train. Do not assume agreement from a populated
draft, automatic suggestion, or previous conversation.

### Give the coordinator an exact reviewed idea

Save the draft locally. The coordinator can inspect its handoff without
checking any environment or starting a trial:

```sh
agentic-automl prepare-handoff --intent-draft idea.json --language zh
```

This returns a fingerprint of the exact draft bytes and an appropriate
state (discussion open, paused, research open, or idea review needed).
Once the person has actually reviewed and agreed to the idea, the
coordinator may pass that fingerprint as `--confirmed-intent-sha256`.
Only a matching supported proposal triggers the selected workflow's
[preliminary local environment check](workflow-setup.md). If the draft
has changed, it waits for review instead of checking the old route.
A paused or research-only idea never triggers the check, even with a
matching fingerprint. If the environment is missing a component,
the original route stays intact.

This does not authenticate human approval: the assistant must only pass
the fingerprint after actual approval, not manufacture agreement from a
hash. There is no autonomous executor, no data path or training command
in the handoff result, no installation, and no permission to fit.
A successful environment check still requires review of the samples
and desired answers; a subsequent trial requires its own confirmation.
The original goal remains in the private local draft, not repeated in
the handoff result. The output is local bookkeeping for a coordinator,
not a message or reminder to the user.

### Use the right next question, not another survey

- If the desired answer is unknown, ask about the answer first.
  A file type alone does not settle the task.
- If the answer is known but the information available when
  predicting is unknown, ask what the model would see.
- For a numerical measurement idea, ask whether the table already has
  all numerical answers, none, an earlier measurement plan, or a mixed
  set without that plan. Do not assume a completed regression dataset.
- For a recording-category idea, ask whether each short recording should
  receive one sound category (not personal identity), or the answer is
  something different such as words or when an event occurred. Do not guess
  from the file type.
- For a forecast, ask whether the person needs the next reading
  or a longer future sequence, then whether actual earlier
  readings will be available. Do not turn a week-ahead forecast
  into next-step prediction without their decision.

For a clearly different task, keep it as a research question:

```sh
agentic-automl draft-intent --language zh --goal "从叶片照片定位每一个病斑" \
  --answer-kind other --input-kind image
```

The result is `research_only`, with no proposed route and no
suggested model command. This is not a refusal to discuss the
idea, just an honest statement of the current implementation
boundary. We can keep exploring what a useful test would look
like. If the person says "not sure yet", leave the question open
and avoid repeated nudges. With an explicit `--pause` the helper records
`intent_paused` and returns no question or proposed route, preserving
whatever dimensions the person has specified. Omit `--pause` when
they wish to resume. The helper itself sends no messages.

### Supported proposed contracts

| Answer | Available information | Possible next local check |
|---|---|---|
| Category | Local small table | `check-csv` |
| Numeric value | Complete local numerical answers | `check-numeric-target` |
| Numeric value | Wholly unanswered candidate table | `plan-numeric-measurements` |
| Numeric value | Earlier local measurement plan | `check-numeric-measurement-answers` |
| Numeric value | Mixed answers, explicitly use old answers for fitting only | `plan-numeric-supplement` |
| Numeric value | Earlier supplemental measurement plan | `check-numeric-supplement-answers` |
| Category | Text record | `check-text-data` |
| Whole-image category | Picture | `check-image-data` |
| Next reading, actual past readings available | Regular time series | `check-forecast-data` |
| One category per short recording (not personal identity), explicitly chosen | Audio recording | `check-audio-data` |

A numerical measurement idea deliberately asks one more question
about the availability of answers. For example, after the person says
they have input measurements but no actual answers yet:

```sh
agentic-automl draft-intent --language zh --goal "想研究纸样晾干时间" \
  --answer-kind number --input-kind table --numeric-answers blank
```

Other explicit choices are `recorded` (complete answers), `planned`
(earlier TrialPlot measurement plan), or `mixed` (some answers without
an earlier plan). The mixed route stays open for research: do not
invent missing values, discard the known ones, or silently repartition.
If the person chose a local mixed table, the optional read-only
`check-numeric-answer-coverage` is available for counts and linked groups;
it proposes no split and is not a training route. A blank count is not
a required answer budget. After discussion, if the person explicitly
agrees to use the existing answers for fitting **only**, choose
`supplement` instead of `mixed`. This proposes the separate
`plan-numeric-supplement` route, not the all-blank planner. If they
already have a reviewed supplemental plan, choose `supplement-planned`;
the next proposed check is `check-numeric-supplement-answers`.
Neither replaces the original goal or authorizes fitting. A changed
choice requires its own fresh confirmation before even the scoped
environment check.

For an existing plan, keep its original candidate table and worksheet or
answer copy; explicitly review and import a small worksheet if needed,
then check the full answered copy. The handoff only names the next
read-only check and checks imports once the new proposal is confirmed.
It never exports a worksheet, collects answers, trains, or repeats a
completed task on its own. See [the fictional measurement walkthrough](../examples/paper-drying/README.md)
and [numerical measurement guide](numerical-prediction.md) for actual
data and confirmation boundaries.

Omit the availability choice when undecided. The proposed question,
rather than an environment check, is returned even if someone supplied
the draft fingerprint. Old saved numerical intent drafts lacked this
choice, and the old unanswered availability question did not offer
the supplemental choices. Preserve those drafts in history and make
a new proposed draft after discussion. The previous confirmation does not apply. Existing
non-numerical drafts keep the same structure.

A recording-classification proposal deliberately needs an additional
scope choice, because a category and a recording can also mean speaker
identity or locating events. For example, after the person says they
want to classify the kind of sound in each short recording:

```sh
agentic-automl draft-intent --language zh --goal "我想判断每段录音是哪种声音" \
  --answer-kind category --input-kind audio --audio-scope whole-clip-category
```

Omit the scope if undecided; the next question is about the intended
answer, not audio encoding or model architecture. `--audio-scope other`
keeps the idea in research-only state, and `--pause` still produces no
question or proposed action. The [local recording workflow](audio-preparation.md)
has specific limits: short mono PCM recordings, explicit source-separated
trial, and bounded category counts. Its cross-corpus experiment is
small and imperfect. A proposal is not proof that it will fit the
person's idea or a license to open recordings.

All other combinations either need clarification or remain an
open research goal. The next check is a name for the assistant,
not a ready-to-run command. Check current workflow limitations,
file and column choices, repeated samples and evaluation needs
before proposing a real trial. Never treat the existence of a
check as proof a model can learn the answer.

The local JSON contains the goal exactly as supplied and its
fingerprint. Goal text can be private; preserve it locally and
review before sharing. The helper does no network operation,
opens no data files, imports no ML stack, and never fits. It
is separate from the optional planner and from the paper-style
model-ranking benchmarks. None of the output establishes SOTA.

Verification in the development branch: seven targeted contract
tests cover all nonforecast answer/input combinations, each forecast
horizon/history pair, pause, preserving the goal, no automatic route
without proposed dimensions, and a CLI check that blocks ML imports
and sockets. Six lightweight CLI tests also passed. A newly built
wheel was separately installed from outside the checkout into a
diagnostic empty venv with `--no-deps` only to check this helper
(no NumPy or Pillow installed): numeric proposal and pause both
worked with socket operations denied and no files written. Wheel
SHA-256 `6226b5d9ddfb02df91aa2c01b791d55ac52d2f6cc7894e41685348265be2d85c`.
Use the ordinary dependency installation for actual model training;
the isolated no-dependency probe is not a full installation recipe.


Recording scope extension: eight intent tests and a separate
[11-case scripted scope replay](../benchmarks/agentic/audio-intent-contract.json)
(three proposed recording checks, two clarification states, five
research-only states and one pause). Every case starts with no guessed
route; all owner-review guards remain in place.
SHA-256 `0fec470cd7576685626a621200ebb93da3b12dbb3c64ec80946c1adabc509839`.
The preceding 25-case contract replay stays byte-identical. The earlier
factorized-model diagnostic keeps its historical five-family capability
alphabet; its 25 stored hypotheses reproduce the old contract output.
Do not silently re-score the old benchmark using today's expanded
capability map. The new scripted replay tests bookkeeping, not natural
language understanding or agent quality.

The coordinator handoff extension was tested in a fresh installed Linux
environment, without Pillow and again after adding the optional wheel.
Twelve invented idea and confirmation cases per environment, each replayed
twice, produced identical outputs. Only the confirmed picture idea's
environment outcome differed: missing dependency versus preliminary pass.
Paused, clarification, research, stale and pending approval states did
not run the ML stack; socket operations were blocked throughout.
No personal sample was opened and only the explicitly supplied draft
was present. The six new handoff tests plus eight intent, nine doctor
and two benchmark contract tests passed. The [exact local build receipt
and 24 scenario results](results/handoff-development-2026-12-24.json)
record the evidence. These are scripted coordinator transitions with
invented confirmations, not a benchmark of a live language model, human
usability, authentication, Windows, or an end-to-end automated agent.

### Keep the coordinator pointed at the current idea

When the conversation can revise or pause an idea, use a single private,
local state file per idea. This optional revision guard fixes a specific
gap in a stateless fingerprint: after the person changes A to B and
later returns to exactly the same A bytes, the first A confirmation
must not become current again.

After the person and assistant have discussed what should be recorded,
create a new local state:

```sh
agentic-automl record-intent-revision --state-file idea.sqlite --intent-draft idea.json --create
```

The state contains only the current draft's byte fingerprint and an
opaque, new revision token; no goal text or user data is stored in
it. Its path is explicitly chosen. It never overwrites an existing
file on creation. No data or model is inspected. The separately
saved draft remains local and may contain private information.

For an actual new proposal, correction, pause or resumption, save the
new draft separately (preserve the old result) and use the **last current**
revision from the state:

```sh
agentic-automl record-intent-revision --state-file idea.sqlite \
 --intent-draft revised.json --expected-revision CURRENT_TOKEN
```

It compares and updates the current pointer in one local database
transaction. A stale token is refused; do not retry with a fresh token
without reviewing the actual current proposal. Re-recording precisely
the same current draft is a no-op, not a new revision. A changed draft,
even returning to earlier bytes, receives a distinct revision token.
A paused draft can be reviewed without a check; to resume, explicitly
record the resumed draft as a new revision.

Inspect the current draft without any confirmation:

```sh
agentic-automl prepare-current-handoff --state-file idea.sqlite \
 --intent-draft revised.json --language zh
```

Only after the person actually agrees to that current version, repeat
with `--confirmed-revision CURRENT_TOKEN`. This may run the same
read-only environment check as before. An old token or an old draft
is refused before the diagnostic. If the current pointer changes
during the diagnostic, its obsolete recommendation is also suppressed.
Every successful response carries the revision token. Recheck the
current revision before acting on a later response.

The revision token is **not authentication**, never grants permission
to train, and is not persisted as approval. It prevents stale
references in a coordinator that uses the same intact state file for
the idea. Copying, restoring or replacing an old database can bypass
that freshness property; it is not a security boundary against a
writer with filesystem access. Use a trusted file on a local disk,
not a shared or synced filesystem. There is no distributed locking,
global history, authorization service or automatic message. The
stateless handoff remains available for independent one-off review;
do not fall back to it when a revision fails. The coordinator must
still ask the person rather than infer a scope change from a model.

Verification: six revision tests include 30 repeated two-writer contests
(one replacement succeeded in each, and the stale writer refused),
pause/resume, A→B→A, an actual state update during a read-only diagnostic,
duplicate-create refusal, and subprocess checks without ML imports or
sockets for pending/stale paths. Together with handoff, intent, doctor
and lightweight CLI regressions, 35 tests passed. In addition,
[`scripts/smoke_revision.py`](../scripts/smoke_revision.py) ran from outside
the checkout in a fresh installed Linux Python 3.12.16 environment
(ordinary base dependencies only). Two independently created states
each ran 11 invented scenarios; the normalized outcomes matched
exactly (opaque random tokens intentionally differ). Only three
explicitly confirmed current revisions ran actual local environment
checks; the remaining paths blocked ML imports. All subprocesses
denied socket operations. No samples, training, model files or
notifications were involved. The [scenario receipt](results/idea-revision-development-2026-12-24.json)
SHA-256 is `137580f80b93b63d162ee0c3f96c9c27419544cdf9e38277a31eaecb533f0542`.
Tested development wheel: 129,553 bytes,
SHA-256 `4ecc0598a6a9a66f7b237e65f7784f571e4012d70517d15a880e4990d2ea9483`.
This is a local installed run, not a published binary, live language
model evaluation or cross-platform guarantee.

### Numerical answer progression: installed development replay

The later installed-package replay exercised all 16 invented handoff
cases twice from outside the checkout (Python isolated mode, socket
audit denied; ML imports forbidden during discussion/unconfirmed
cases). The five numerical cases produced, respectively, discussion,
complete-table check, blank measurement plan, earlier-plan answer
check, and open research. No case gave training permission. Old
numerical drafts without this dimension were refused and a changed
answer-status revision invalidated earlier confirmation. All 32
targeted intent/doctor/handoff/revision tests passed; exhaustive
comparison against the previous implementation found 368 non-numeric-
table draft combinations byte-identical (including languages and
pause). The two smoke replays matched byte-for-byte. These are
deterministic bookkeeping tests, not evidence that a live agent
interprets a human correctly. [Receipt](results/numeric-intent-handoff-development-2026-12-25.json).

### Optional local discussion partner (experimental)

The fixed questions above are not a language model. For a local model
to contribute an idea or a short explanation without taking over the
project, an experimental command can use an explicitly trusted
`llama-completion` executable and local Qwen3 GGUF weights:

```sh
agentic-automl draft-intent --language zh --goal "我想研究纸样的晾干时间" \
  --answer-kind number --input-kind table > idea.json
agentic-automl discuss-local --language zh --intent-draft idea.json \
  --backend /path/to/llama-completion --model /path/to/Qwen3-4B-Q4_K_M.gguf \
  --trust-local-backend
```

It verifies the saved draft against the actual contract before calling
the optional local model. The authoritative question/research state and
draft fingerprint remain independent of the advisory model text.
It does not infer new route dimensions, read a training dataset, change
the draft, grant approval, start training, install models or use a remote
provider. A paused draft never calls the model. A failed or incomplete
reply leaves the fixed question/state unchanged. If a fixed question is
already present, an overt additional question in the generated text
is suppressed; this narrow punctuation guard is not a semantic safety
check. The coordinator should review model text before displaying it
to the person. No automatic fallback or notification.

The model sees the original goal and the verified proposed discussion
state, not a dataset path or credentials. The chosen executable is
trusted local software, **not sandboxed** by this command; use a
backend and model you trust. Local CPU generation is limited to 160
tokens, 90 seconds, and one call. The temporary prompt is deleted
after return. There is no automatic model download. This adapter is
tested against the pinned Qwen3-4B Q4_K_M and llama.cpp b13504
backend; other templates, platforms and model output quality are not
validated. It is optional and is not the production discussion agent.

In the December 25 installed-wheel walkthrough, six actual local model
requests on invented Chinese ideas returned complete suggestions before
the overt-question guard; a seventh, paused idea made no model call.
Two suggestions supplied additional questions despite the fixed contract.
After adding the guard, the same six requests exposed four suggestions,
suppressed those two extra questions, and retained all seven draft
fingerprints, states and fixed questions. The other four generated texts
were exactly the same. The crack-localization case remained a research
goal rather than becoming whole-image classification. All model output
is still provisional; the examples do not establish correctness,
naturalness or real-user usability.

Reproduce from a fresh working directory using an installed wheel:

```sh
python /path/to/TrialPlot/scripts/smoke_discuss_local.py \
  --backend /path/to/llama-completion --model /path/to/Qwen3-4B-Q4_K_M.gguf
```

[Before guard](results/local-discussion-unguarded-development-2026-12-25.json)
and [after guard](results/local-discussion-guarded-development-2026-12-25.json)
record the invented goals and actual model responses. The final wheel
SHA-256 is `6e9438b4266ea2f544c56f59e41509fc3d64c2a73befc101a56865d684c354e6`;
Qwen3-4B GGUF SHA-256 is
`7485fe6f11af29433bc51cab58009521f205840f5b4ae3a32fa7f92e8534fdf5`.
The smoke harness blocks Python socket operations, not the trusted
native executable at the operating-system level.

### Come back to the same research desk

If the person would like to reopen the full idea later without keeping
track of a separate JSON file, explicitly **choose to save the idea locally**.
The existing fingerprint-only mode above remains unchanged. The separate
desk mode stores the full current draft (including the original idea in
the person's words) as plaintext in a local SQLite file. Do not share,
sync or commit that file. It is not encrypted or a secure deletion or
authentication mechanism; old bytes may remain in storage or backups.
Use a new path; there is no implicit upgrade of an earlier pointer.

```sh
agentic-automl save-desk --state-file desk.sqlite --intent-draft idea.json --create
agentic-automl open-desk --state-file desk.sqlite --language zh
```

The second command works in a fresh process without the draft file.
It returns the original goal, explicit proposed choices, one remaining
question (if any), and current revision. It does not inspect other files,
start a model, send a message or run training. A paused idea stays
paused. The coordinator does not acquire permission merely by opening
the desk. After actual agreement to this revision only, add
`--confirmed-revision CURRENT_TOKEN` to check the local environment.
The result may name the next read-only sample review; it is still not
training permission.

If the person changes their idea, create a revised intent draft and
replace its saved current snapshot with the last reviewed revision:

```sh
agentic-automl save-desk --state-file desk.sqlite --intent-draft revised.json \
  --expected-revision CURRENT_TOKEN
```

Both the current revision and draft content are replaced in one
transaction. Expired confirmations and concurrent losing revisions
are rejected. A → B → A does not revive the first A confirmation.
If the saved content is missing, corrupt, mismatched or too large,
the operation stops; there is no automatic repair, retry or fallback.
The returned result omits a superseded idea if it detects a revision
change during the read-only diagnostic. It is a snapshot, not a
reservation against future revisions. No dataset records, task execution,
finished models or broader project history are stored by this desk
integration.

**Installed evidence.** The same locally built wheel was installed in
Python 3.12 and 3.10. Each of ten commands ran in a separate isolated
Python process outside the repository with socket operations blocked:
create a fictional rolling idea, save, reopen without the original
draft, explicitly confirm and do the real read-only environment
diagnostic, pause, reopen paused, resume, refuse old confirmation,
and finally reopen ready for review. Both versions produced the same
ten states and only the local SQLite file remained. Seven new tests
plus seven existing revision and eight existing handoff tests pass
in each version; these cover concurrent writes, stale confirmation,
corrupt contents, and the unchanged fingerprint-only mode.
See the [installation receipt](results/saved-desk-installed-2026-12-25.json)
and `scripts/smoke_saved_desk.py`. Scripted confirmations and an
invented idea, not a human usability study. The interactive research
desk is still a separate design, not implemented by these commands.

### Keep the current source discussion with the desk

For a saved desk with a proposed classification, numeric prediction,
or one-step forecasting idea, the coordinator can retain an explicitly
selected reviewed public candidate and the person's answers without
rewriting the original idea. Example (fictional goal, existing reviewed
Seoul hourly source):

```sh
agentic-automl save-desk-source --state-file desk.sqlite \
  --expected-revision CURRENT_IDEA_REVISION \
  --source seoul-bike-hours --target rented_bike_count --language zh
agentic-automl open-desk --state-file desk.sqlite --language zh
```

The response includes `current_source`: the exact candidate, limitations,
current answer choices, one remaining question (if any), its fingerprint,
and an independent source revision. The candidate is not selected by the
command; the person chose it. An unresolved, refused, or fully discussed
source remains a draft, with no dataset preparation or training.
In particular, a reviewed title is not proof that a source matches an idea.

After the person actually provides an answer, update only that answer,
using both current revision tokens:

```sh
agentic-automl save-desk-source --state-file desk.sqlite \
  --expected-revision CURRENT_IDEA_REVISION \
  --expected-source-revision CURRENT_SOURCE_REVISION \
  --source seoul-bike-hours --target rented_bike_count --language zh --inputs yes
```

Omitted answers retain their current values only for the exact same
candidate and idea. Choosing a different answer column or source resets
the old answers; switching A → B → A gives a fresh source revision.
A paused, revised, or unsupported idea cannot use its previous source
discussion as an active selection. If an older review exists,
`earlier_source_inactive` identifies that fact without exposing its text
or asking another question. The historical card stays inactive until
replaced by a new explicit discussion; there is no full history manager
or automatic restoration. Current-source changes during a read-only
environment diagnostic are reflected when a fresh desk snapshot returns.
An outdated token or a corrupt active card fails closed.

This is a local coordination step toward a unified research desk:
the idea and source review are retained in the same explicitly designated
private plaintext SQLite file. Source revisions are not authentication
or permission to acquire data, and no acquisition/model fitting is
implemented by these commands. The separately confirmed
[public-source preparation](public-data.md) still exists. Use the
current-desk preparation below to bind a new preparation to both active
revisions.

An actual installed wheel completed the same thirteen separate
offline process steps on Python 3.12 and 3.10 (socket operations blocked).
The real reviewed 8,760-row Seoul source metadata appeared on the card;
no data records were acquired. The scripted answers went from unknown
through a refused evaluation and back to ready; a stale source token
was rejected and a paused idea had no active card. Both processes left
only the saved desk file. Eight new tests and eighteen existing
source/revision/desk tests pass in each Python version. See the
[installed receipt](results/desk-source-installed-2026-12-25.json)
and `scripts/smoke_desk_source.py`. These are scripted confirmations,
not a human user study or live graphical interface.

### Prepare a source from the current desk, not from a copied old card

A complete source discussion is still only a draft. After the person
explicitly agrees to prepare that exact current source, use both
revision tokens from the open desk and choose one acquisition method:

```sh
agentic-automl prepare-desk-public-data --state-file desk.sqlite \
  --confirmed-revision CURRENT_IDEA_REVISION \
  --confirmed-source-revision CURRENT_SOURCE_REVISION \
  --source-file downloaded-reviewed-source.zip --output prepared-data
```

Use `--allow-public-data` **instead of** `--source-file` only when the
person wants the fixed reviewed public archive fetched. The command
does not send the goal to a search service. It reuses the existing
bounded download/verified local source, conversion, license/citation,
and pinned source-review bundle format. The idea and source tokens
are not authentication and never confer training permission. No
draft model, new sample request, or retry begins automatically.

An unresolved or refused discussion, changed idea, expired source
revision, corrupt input, or existing output location stops before
preparation. If the idea or source changes while data is being
acquired/converted, the transfer may already have occurred, but no
bundle is published for that stale decision. The final local output
creation and rename are guarded by checking both revisions under a
short SQLite writer lock shared by cooperating desk commands; no
network transfer or conversion holds the lock. It does not prevent
an external program from modifying files or a user from subsequently
revising the idea. The export is a historical snapshot and not a live
board status or blanket approval.

The bundle can be independently verified with `check-public-bundle`
and used for a separately reviewed trial or forecast draft as before.
The unified proposal and execution below bind the next trial to the
active desk, with a separate explicit review before training.

**Installed evidence:** the same wheel on Python 3.12 and 3.10 executed
ten separate offline processes using the actual pinned 604,298-byte
Seoul archive. An unresolved source and a stale source token both
refused preparation without output. The current reviewed source
produced the real 8,760-hour CSV
(`626385db0b8c1d1b6481f80f0dc98c872513416612733bfdfe2c4082c142a8ab`),
source manifest and source review. All three files were byte-for-byte
identical to the existing separately reviewed preparation and to the
other Python version. The original desk database was byte unchanged.
The existing rolling forecast draft accepted the original idea and
the verified bundle with explicit time boundaries and historical lags;
its model output folder was absent. Seven new tests include actual
simulated transfer callbacks that revise the idea, change source
choices, or revert them during acquisition; each prevents publication.
Thirty existing related tests also pass per Python version.
[Installed receipt](results/desk-prepare-installed-2026-12-25.json) and
`scripts/smoke_desk_prepare.py`. The example is scripted and uses
a local file, not a new live download, user study, or training run.

### One proposal for the current desk, regardless of numerical answer type

After preparing the selected source, the coordinator can draft the
experiment from the original saved idea rather than asking the person
to re-enter it. The same command works for the current reviewed public
classification, point regression, and one-step forecasting sources.
Only the scientific choices pertinent to the task are required.

For a table whose answer is a category or a measured number, agree
on how many existing training answers to use first:

```sh
agentic-automl draft-desk-trial --state-file desk.sqlite \
  --expected-revision CURRENT_IDEA_REVISION \
  --expected-source-revision CURRENT_SOURCE_REVISION \
  --bundle prepared-data --budget 80 --output model-trial > trial-draft.json
```

This is a training-label budget, not a request for new measurements.
The value above is an example, not a default. For a current rolling
forecast, instead agree on time boundaries, earlier observations and
use of all eligible historical training observations:

```sh
agentic-automl draft-desk-trial --state-file desk.sqlite \
  --expected-revision CURRENT_IDEA_REVISION \
  --expected-source-revision CURRENT_SOURCE_REVISION \
  --bundle prepared-data --output model-trial \
  --validation-start 2018-08-01T00:00 --review-start 2018-10-01T00:00 \
  --lag-step 1 --lag-step 24 --lag-step 168 --use-all-eligible-history > trial-draft.json
```

The example boundaries are for the historical Seoul source. Use
`--calendar-only` instead of any lag steps only when that is the
actual agreed information. The coordinator does not reinterpret
the goal or switch a rolling task into point regression. Missing
choices, mismatched options, an unreviewed or different source bundle,
and outdated revisions are refused.

The returned envelope holds the exact same native public trial/forecast
proposal, bound to both desk revisions. It includes the data and split
checks, counts, original goal, and the selected output path. Review it;
the command has not started training. A separate read-only replay
validates the current desk and the complete native draft and returns
the exact saved bytes' hash for a future confirmation:

```sh
agentic-automl check-desk-trial --state-file desk.sqlite --draft trial-draft.json
```

Editing the envelope, changing a source, changing the idea or changing
and reverting it does not reactivate the older proposal. A prepared
bundle without the exact current reviewed-source record is refused.
The proposal is a snapshot, not an authorization or an automatic
job. Execution requires the separately confirmed desk command below. The
existing independently reviewed native commands remain available;
do not use them as a fallback for an expired desk confirmation.

**Installed evidence:** three real pinned public sources (UCI Raisin,
UCI Energy Efficiency simulated heating, UCI Seoul Bike Sharing)
were prepared from local originals, independently in Python 3.12 and
3.10. Each of three invented goals took ten separate offline CLI
processes (30 per version), including refusal of a missing budget or
time choice, native draft comparison, read-only replay, and refusal
after source review changed. Both versions reproduced all results
including exact native-draft hashes after normalizing temporary
absolute paths; no model directory was created.

| Reviewed source | Fit pool / validation / review | Explicit fit choice |
|---|---:|---|
| Raisin measured features, variety | 540 / 180 / 180 | 80 existing labels |
| Energy Efficiency simulated heating | 512 / 128 / 128 | 80 existing answers |
| Seoul observed hourly counts | 5664 / 1464 / 1464 | all 5664 eligible earlier observations, lag 1/24/168 |

Seven new tests and seventeen existing related tests passed in
each Python version, including an idea change during native drafting,
tampered envelopes, and source review reversion. The
[installed receipt](results/desk-trial-installed-2026-12-25.json)
and `scripts/smoke_desk_trial.py` record the concrete evidence.
These are scripted, local public-source proposals, not performance
improvements, completed model runs, or a visual user study.

### Run the exact desk proposal after explicit agreement

Once the person has reviewed the full proposal and explicitly
confirmed its exact saved-byte fingerprint from `check-desk-trial`,
the coordinator can run the local trial through one entry point:

```sh
agentic-automl run-desk-trial --state-file desk.sqlite --draft trial-draft.json \
  --confirmed-draft-sha256 CHECKED_DRAFT_SHA256
```

This does not invent a budget, choose a different source, start new
measurement tasks, or modify the saved idea. It independently
reconstructs the whole proposal, verifies the prepared data, checks
both active desk revisions just before commencing the existing
native trainer, and makes one bounded run. Its existing training,
validation and separate final-review protocol is unchanged.
Validation chooses the model; final-review outcomes do not trigger
a retry. A changed fingerprint, changed or missing source, outdated
revision or already existing output is refused. Do not replace an
expired proposal with a fresh token without actual review.

A desk edit after training starts does not forcibly interrupt numerical
kernels. The model may have already been trained, but the cooperating
local desk writers' short lock around final publication checks both
revisions again, so the outdated draft does not produce a new output
folder. A stale result emits a clear error saying training may have
run and that no current result was published. No lock covers model
fitting; no retry or new training starts automatically. This is not
a queue, live progress stream, cancellation service or distributed
synchronization mechanism.

A successfully published local result contains the usual native
model and review report, the exact original desk proposal, and a
desk receipt referencing the exact native draft, native receipt, and
model report hashes. The desk state is not silently changed by the
execution. A new idea can continue separately. The result is a
historical recorded snapshot, not an assertion of accuracy on future
data, authentication, or a new authorization to fit again. Keep
private goals and local paths in the proposal/receipts local.

**Actual installed runs.** Three invented ideas went from a saved desk
to source review, preparation, proposal, explicit confirmation,
native training, held-out review and export. Python 3.12 and 3.10
each executed 33 separate offline CLI processes with sockets denied,
including a wrong-confirmation refusal and duplicate-output refusal
for every source. For each case in each environment, a separately
confirmed native control used identical data, budgets and settings:
model-file and split bytes matched exactly. The desk receipt linked
the exact confirmed envelope and native receipt; the desk database
itself was unchanged. Across both versions all review metrics matched,
while model-file fingerprints remain environment-specific.

| Source | Existing training answers | Separate validation / final check | Observed review |
|---|---:|---:|---|
| Raisin shape classification | 80 | 180 / 180 | balanced accuracy 85.00% (153/180) |
| Simulated building heating load | 80 | 128 / 128 | MAE 4.31739; all 128 predictions above the recorded answer |
| Seoul hourly observed rentals | 5664 | 1464 / 1464 | rolling MAE 97.72868, RMSE 155.28496 |

Five new tests plus seventeen earlier trial tests passed per version.
The new tests include changed source during native replay (no fit),
changed idea during fitting (no exported result), tampered draft,
and exactly one export for a fixed output. [Measured installation
receipt](results/desk-run-installed-2026-12-25.json) and
`scripts/smoke_desk_run.py` reproduce the integration. No model files
or original records are published with the receipt. These are reused
development data and scripted confirmations; this does not establish
SOTA, a general AI researcher, human usability, or an implemented
graphical board. The supported path remains local and bounded.
