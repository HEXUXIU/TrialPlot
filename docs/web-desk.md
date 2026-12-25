# The local TrialPlot research desk

An implemented first interactive slice, not a screenshot or hosted
service. Start it from the installed package:

```sh
agentic-automl desk --state-file my-idea.sqlite
```

Open the printed **127.0.0.1** address in a browser on the same
computer. The command binds only to loopback and does not open a
public listener or send an address to anyone. Press Ctrl+C to stop it.
The explicitly selected local desk file retains the current idea;
use a new path for a distinct experiment. The full draft is local
plaintext, not encrypted. Do not commit or share it.

The opening screen accepts an idea, saves the exact text, asks one
question at a time using the existing explicitly chosen intent
contract, and supports pause, reload, resume, and review. Confirming
a complete proposal runs the existing read-only environment check,
not training. Unsupported goals stay open for exploration. The current browser also supports a review of the explicitly selected
known public-source metadata (described below). Actual preparation of reviewed public data is also connected below.
Trial proposal execution, prediction and model export still use the local CLI. The fixed explanatory
questions are not a live language-model conversation.

## Design direction

The owner pointed to the warm design and motion of Kimi before its
later redesign. The [official Kimi brand book](https://www.kimi.com/resources/kimi-brand)
describes warmer white and subtle interaction-led motion. That is a
reference for atmosphere, **not** a copied brand, layout or mascot.
TrialPlot uses its own leaf-and-soil mark, warm paper, muted
green/brown, reading-friendly hierarchy, generous breathing space,
and a small adjacent status board; on a phone the same content
stacks vertically. No push notification, artificial urgency,
confetti, constantly bouncing element, or infinite spinner.
The small card entrance/hover transitions respect reduced-motion
preferences. The question and board have text labels; controls have
visible focus and a nominal 44px minimum target height.

## Evidence and limits

Five unit/HTTP tests pass in both Python 3.10 and 3.12, including
real loopback requests, exact local draft storage, pause/reopen,
unsupported goal preservation, and stale mutation refusal. A fresh
installed wheel in each environment serves the included CSS and JS
with identical bytes. Ten or fewer local HTTP interactions cover
create → category → table → review → pause → reopen → resume →
explicit check, with a stale confirmation rejected, exactly one
local state file, and no training. See
[HTTP installation receipt](results/web-desk-http-installed-2026-12-25.json).

The local Chromium executable was absent; the official Playwright
browser download received HTTP 403, and the cloud browser could not
reach the loopback port. The separate browser CI workflow ran the first installed UI with Playwright
on an ephemeral runner, using only invented ideas and fictional screens.
[Browser CI run 1](https://github.com/HEXUXIU/TrialPlot/actions/runs/51746790769)
succeeded on Chromium 151.0.7922.34: 1280px desktop, 360px mobile
with no horizontal overflow, first keyboard focus on the idea box,
minimum mobile button height 46.39px, reduced motion disabled animations,
stale second tab refused, zero JS page errors and zero external requests.
The three actual screenshots were downloaded, hash-verified and visually
inspected. The warm palette, spacing and natural content hierarchy are
visible; the mobile board is lengthy, so the new slice adds a compact
current-stage label without hiding the board. [Browser run evidence](results/web-desk-browser-ci-1-2026-12-25.json). No public web service
or user data involved.

These scripted checks are not a human usability study. Further work
will wire the real source and model trial flows, then assess whether
beginners can reach an exportable model without ML expertise.


## A real source discussion on the same desk

After confirming the idea, the browser lists the matching *kind* of
the fixed reviewed public-source registry. It does not claim relevance
or pick a title for the person. Each option shows the recorded answer,
record count, and concrete limits in plain Chinese. The full original
source/citation/license and limitations remain available in an expandable
detail. Classification, point regression and historical forecasting use
the same source review contract. Other ideas are preserved without
a forced catalog match.

Select a candidate explicitly, then answer one question at a time:
what inputs are available, what answer is actually wanted, and what
the source can verify. A refusal remains visible without changing the
original goal. Resetting a discussion is explicit, changing candidates
does not inherit choices, and a stale source token cannot overwrite a
new decision. The source card is saved in the same private local desk;
reload returns the current question or complete review. Leaving a
source discussion temporarily quiet does not rewrite its revision.
The actual source preparation and model training do **not** start on
these operations. Preparation is a separate explicit choice below.

Both installed Python versions completed the actual HTTP flow using
the real reviewed 900-record Raisin metadata (not downloaded records):
choose, answer, reject, reload/reset, answer three questions and
reopen ready. Stale source revision was refused. Assets and all
non-version results were identical. Six web-desk tests and eight
source card tests pass on both versions.
[Source HTTP receipt](results/web-desk-source-http-2026-12-25.json).
The expanded browser test will separately verify this new slice;
no new visual result is claimed until that run finishes.

**Real browser evidence for source discussion.** The extended
[Chromium CI run 2](https://github.com/HEXUXIU/TrialPlot/actions/runs/51748437916)
succeeded. Actual interactions included source selection, explicit
refusal, reload of that refusal, reset, all three approvals and reload
of the ready state. 360px mobile still had no horizontal overflow,
keyboard first focus and reduced-motion check passed, minimum mobile
button height 46.39px, no JS errors or external browser requests.
Actual screenshots were downloaded and hash checked; source selection,
ready state and mobile were visually inspected. The mobile card is
long, so the next design collapses the three already confirmed answers
under an explicit disclosure, keeping the current action in view.
[Browser evidence](results/web-desk-browser-ci-2-2026-12-25.json).

## Prepare the actual reviewed data on this desk

The current ready source now offers two explicit actions. Use the
original already-downloaded public file selected with your browser's
file picker, or choose to download the exact registered public original.
No download begins on opening the page or completing source discussion.
The selected file is read by this local browser and sent only to the
loopback application, never to a remote provider. Bounded input sizes
and the fixed candidate's source size/checksum are checked by the
existing preparation routine. A corrupt/different source is rejected;
arbitrary remote URLs and arbitrary local server paths are not accepted.

The server chooses a local sibling working folder keyed to the current
idea and source revision (not a path entered by the browser). The
existing desk preparation guard prevents an outdated idea or source
from publishing a new bundle even if data transfer has occurred.
Concurrent preparing actions in this local server are refused, and
existing output is not overwritten. Reopening the desk verifies the
exact prepared bundle before it displays its row count and data hash.
If verification fails, it reports that the saved bundle needs review;
it does not silently retry. Changing the source selection makes the
old bundle inactive but does not delete it.

**Installed evidence.** Both Python 3.10 and 3.12 installed wheels used
real HTTP requests to send an actual pinned 69,117-byte UCI Raisin
public-source snapshot from the local file. A wrong-size file refused
preparation, then the original produced the native 900-record table
whose SHA-256 is
`47d7b6ae8b3b89d2349f3794a446e0196b3f9f140917920280273ded3f44dc83`.
A second prepare was refused; reopening verified the same table.
No model file was created. Both versions agreed on all non-version
receipt fields. Seven web tests and seven desk preparation tests passed
per Python. [HTTP preparation evidence](results/web-desk-prepare-http-2026-12-25.json).
The third [actual browser CI](https://github.com/HEXUXIU/TrialPlot/actions/runs/51750341889) passed with the independently checksum-verified UCI public fixture and explicit local file selection. The browser saved and reloaded 900 records, with no model created, no horizontal overflow at 360px, no page errors or external browser requests; desktop and mobile screenshots were hash-verified and visually inspected. [Evidence](results/web-desk-browser-ci-3-2026-12-25.json). This is still a controlled reviewed
public-source path, not arbitrary user uploads, automatic acquisition,
or an implemented browser training/export experience.


## Leave an exact experiment proposal on the desk

The prepared data card now opens a separate trial proposal. Classification and
numeric prediction need a whole-number answer budget chosen by the person, not
a hidden default. One-step rolling forecast requires two explicit chronological
boundaries, a calendar-only or known previous-observation choice, and agreement
to use all eligible earlier training records. No default dates, lag choices or
training permission. The displayed counts come from the already-tested native
draft, not estimates from the number of source rows. The final batch is not
used to fit or select a model; prior outcomes in a rolling forecast are usable
only when actually known at the prediction time. Counts are not proof of accuracy.

The local server stores an exact native proposal envelope beside the verified
bundle for the current idea/source, in a sibling file `plan.json`. The model
output directory is chosen by the server and unique to the proposal. The UI
does not submit server file paths, shell commands, or generated training code.
The server replays the saved native proposal before displaying the plan; a
damaged or inconsistent file stays untouched and requires review. A replacement
is explicit and requires the previous exact proposal hash, plus both existing
revision tokens. A short SQLite writer lock serializes the final compare and
atomic save against cooperating desk edits, including separate local server
instances. Reconfirming the same inputs later has a fresh proposal fingerprint.
Changing the idea/source leaves the old folder intact but inactive.

The browser displays actual training, validation, and final-review record counts,
plus exact time boundaries and lag choices for forecast. Editing a saved plan
does not train anything. Relaunching the local server shows the same proposal.
The browser test now covers a second stale tab, explicit edit, reload, and an
updated quiet stage. The next step is a separately approved local run, with
result and model export, not automatic training just because a draft exists.
The plan file is local plaintext (contains the person's original idea and local
paths). This feature is not multi-user or a service; do not expose it publicly.

**Evidence:** actual three public-source HTTP proposals via installed Python
3.10 and 3.12, each source with independent server restart, missing/invalid
decision refusal, stale proposal refusal and source reset. Raisin 80 of 540
training records / 180 validation / 180 final; simulated Energy 80 of 512 /
128 / 128; Seoul 5664 eligible train / 1464 validation / 1464 final, using
1/24/168-hour observations with the August and October 2018 boundaries.
These are counts, not model scores. No model output created. Seven web and
seven native desk proposal tests per Python, including two concurrent local
instances writing the same previous proposal and a corrupted bundle path.
[HTTP plan evidence](results/web-desk-plan-http-2026-12-25.json).
[Fourth actual Chromium CI](https://github.com/HEXUXIU/TrialPlot/actions/runs/51752523564) and CPU tests passed: real public data, plan 80 then explicit change to 90, stale second tab rejected and both plans restored on reload. Mobile 360px with no horizontal overflow, reduced motion and keyboard checks passed, no external requests or JS errors; screenshots hash-checked and visually inspected. [Browser evidence](results/web-desk-browser-ci-4-2026-12-25.json).


## Confirm exactly once, train locally, see the verified result

The proposal now offers an explicit second action to confirm the precise plan
and start training. It sends only the current idea revision, source revision,
and exact plan fingerprint. A durable local execution record is accepted under
the same short SQLite writer lock as plan replacement. Two independent local
server instances cannot accept the same plan twice, nor replace it after
acceptance. Only then does a worker invoke the existing native training path;
the browser can disconnect without resubmitting. An edited idea or source
supersedes the current desk; the existing native publication guard prevents a
stale final output. Work already underway may still consume computation.

The quiet board displays submitted, verified result, or not verified. An
interrupted local process may leave an accepted record with no verified output;
the application does not guess that training succeeded, claim that it never
started, or automatically retry. A failed worker retains a bounded diagnostic
in the private execution record, not in remote logs. The pending card can be
reopened manually and reads status quietly while visible. There is no external
notification or new run on reload.

After the actual native run, read the exact saved proposal, matching native
draft and receipt, model report and manifest; verify the fixed model bytes and
persist their fingerprints. On reopen these are checked again without
deserializing Joblib. Modified output fails closed. The result card shows the
reserved review metrics alongside simple references (including available past
observations for forecast), and the local model folder/filename/checksum, not
the promise of a future result. This is a local export, not browser file
download or remote sharing. A fingerprint alone is not proof that an arbitrary
model is safe to load; load only one's own trusted artifact. Iteration after a
submitted plan still requires a newly reviewed source/idea; no silent retry.

**Actual installed HTTP evidence** on Python 3.10 and 3.12: all three real
public-source routes trained after explicit confirmation and saved model
artifacts. Duplicate submit and plan replacement refused; new server restored
the verified result; modifying one model byte refused the result until restored.
Raisin achieved 85% class-balanced accuracy on 180 final records (constant
reference 50%); Energy MAE 4.31739 on 128 final simulated cases (median reference
14.03445); Seoul rolling MAE 97.72868 on 1464 hours (median 546.91257; one-hour
lag reference 200.31421). All metrics match across Python versions. Each of six
model artifacts was byte-identical within its Python environment to the earlier
independently run native CLI control. These are reuse of the same three scripted
public examples: not a newly independent benchmark win, nor a human usability
study or SOTA claim. Seven web and five native execution tests passed per
version; deterministic mock failure tests verify one acceptance across two
server instances and no automatic retry. [Result evidence](results/web-desk-execute-http-2026-12-25.json).
The fifth [actual Chromium CI](https://github.com/HEXUXIU/TrialPlot/actions/runs/51754717465) and CPU tests passed. After explicit revision to 90 training examples, a real model ran, duplicate submit was refused, and reload restored the actual result. Screenshot showed rounded 87.2% on 180 final records, simple reference 50%, actual 6422-byte model. Mobile 360px with no overflow, keyboard/reduced-motion and no external requests/JS errors; the desktop and mobile screenshots were downloaded, hash-checked and visually inspected. [Evidence](results/web-desk-browser-ci-5-2026-12-25.json).


## Take the model away, including a clear way to use it

Once the current result has been verified, the person can explicitly download
a local ZIP from the same result card. A fixed same-origin POST with session
token plus exact idea/source revision and proposal fingerprint is required;
an unfinished, superseded, modified, or incorrect result is refused. No
user-supplied server path, external upload, automatic execution, or retraining.
The server uses Python's standard ZIP writer with stored (not recompressed)
files, spills large archives to a temporary file, and closes it after sending.
It verifies the receipt chain, manifest and model, then hashes the exact
model bytes copied into the ZIP; a change during the copy is refused. The
current proposal and execution record are rechecked before response publication.
A disconnected client can explicitly retry the download without additional
training. No ZIP is permanently added to the research folder.

The package contains **only the model, its native manifest, a Chinese README
with actual local prediction commands and public source credit, and a blank
input template** (for rolling predictions, a history template containing
only relevant timestamps and empty values; calendar-only forecasts need no
template). No raw training CSV, split records, project goal, or trial report.
The fitted model itself may encode training-derived information, and the
manifest contains field names, so inspect before sharing. The README includes
recorded dependency versions and warns that Joblib can execute code. It does
not guarantee cross-version or cross-platform loading.

The board remains at the result stage. The filesystem location and checksum
stay under a disclosure instead of taking up the mobile result card. Source
and limitations can be expanded whenever needed. Downloading is an explicit
action and not an external notification. A fresh local prediction should
use only new inputs/available older observations. The blank template has no
fabricated answers; the person fills it. Other source/idea changes keep the
previous export on disk and require a separate reviewed trial.

Evidence in the paired installed HTTP test covers three actual public-source
routes on Python 3.10 and 3.12. Each archive contains exactly the expected
fixed filenames; the exported model and manifest match native bytes, and a
fresh separate directory loads the portable model and produces exactly the
same prediction output as the original native model for the same supplied
inputs (not an accuracy claim). For the rolling example, history came from
actual earlier records at the requested lag times, not future labels;
prediction was for the first later time. Repeat download is byte-identical
within one verified trial and does not train again. Wrong hash, arbitrary path,
unfinished result, modified model, and inactive source are refused. The new
browser CI includes actual download and archive inspection: the sixth [real Chromium CI](https://github.com/HEXUXIU/TrialPlot/actions/runs/51756682810) and CPU tests passed. The ZIP had the four expected files and its model SHA matched the visible fingerprint. At 360px there was no horizontal overflow; no JS errors or external requests, keyboard and reduced motion passed. Desktop/mobile screenshots were hash-verified and visually inspected. [Browser evidence](results/web-desk-browser-ci-6-2026-12-25.json). [Installed HTTP evidence](results/web-desk-portable-http-2026-12-25.json). No remote deployment, human usability study, or SOTA claim.


## Start with one's own CSV, not only the public catalog

For a supported table or one-step forecast idea, the data-selection card now
also accepts a user-selected local UTF-8 CSV file up to 2 MiB, with at most 64
unique, nonblank column names and a bounded quoted header. The file picker
does not send a local path or contact an external service. The person
explicitly chooses to save the original bytes in the trusted local desk
SQLite file. That database is private plaintext, not encrypted. Only column
names, byte count and snapshot fingerprint are shown; no data-row values are
returned. This preview deliberately does not inspect the data record contents
or infer which column is the answer. Malformed or incomplete rows will need
the later full data audit. The file's source and rights must be checked by
its owner; it is never submitted to the public registry.

The person assigns every column a role with no guessed defaults: exactly one
answer and at least one available numeric/categorical input for table
classification; numeric inputs only for numeric predictions; one optional
sample/source grouping or explicitly ignored columns. Classification allows up
to four categorical inputs. Rolling forecasts require one time and one answer
column, with other columns ignored. Separate acknowledgements review inputs
actually observable at prediction time and groups of repeated measurements
(or chronological evaluation for time series). These are owner decisions,
not proof that a column is safe or that rows are independent.

Store the original CSV snapshot and the ordered column decisions with
independent SHA-256 fingerprints. Source changes and role edits compare both
the exact current idea and source/private tokens under a SQLite writer
transaction. A new choice invalidates stale browser tabs, including repeated
A→B→A changes. An altered local snapshot or roles file fails closed. Switching
from public data to a local file invalidates the old public review (existing
model folders are not deleted and stale public publication cannot finish).
Switching back requires the exact current local-file token, then a new public
review; the earlier local copy is inactive in the desk database, not securely
erased. Replacing a local file explicitly replaces the stored snapshot and
resets all role choices. Old idea revisions do not reactivate a file.
If using the public-source CLI to switch, pass the explicit
`--expected-private-revision` obtained from `open-desk`.

**Scope:** this version actually saves and restores an arbitrary own-file
header and role discussion, but has not yet run an own-file record audit,
budgeted training draft or model fit. The next step is to connect the existing
native CSV classification, numeric and chronological checks to the exact
private snapshot/roles, not train automatically after column choice.

Three scripted own-file copies derived from pinned public data (900 Raisin,
768 Energy, 8760 Seoul records) use renamed arbitrary columns, and a
fictional note field which is explicitly ignored. Installed loopback endpoint
tests check exact raw BLOB bytes and fingerprint, no row values in the response,
explicit role choices, restart, stale tokens, and switching to a public
source only with the current private token. This is not an evaluation of
whether the renamed table is useful for a particular idea. Public flows and
their tests remain unchanged; no model file created on the private preview.
The two installed Python versions returned identical owner-file receipts and public fallback plan/data summaries, and 40 targeted tests per version passed (including private snapshot, role hash and stale/public race controls). [Actual HTTP evidence](results/web-desk-own-csv-http-2026-12-25.json). The seventh [actual Chromium CI](https://github.com/HEXUXIU/TrialPlot/actions/runs/51758657349) and CPU tests passed. The owner-file picker stored explicit roles, a stale second tab was refused, and reload preserved them; the public source was then separately reviewed, actually trained, and downloaded. Mobile 360px no overflow, keyboard/reduced-motion and no page errors or external requests; the new role screenshots were hash-verified and visually inspected. [Browser evidence](results/web-desk-browser-ci-7-2026-12-25.json).


## Check recorded data and agree on the actual trial for one's own file

After explicitly saving every column role, the desk now invokes the established
native read-only checks against the exact local snapshot. It temporarily writes
that byte-identical CSV to a private local temporary directory (normally removed
after inspection; abrupt process termination can leave local temporary files).
No new data acquisition, model fit, or external request.

- Category prediction uses the existing `check_csv` split and schema fingerprint,
  including its named categorical/group/ignored columns, duplicate-input rules,
  and training-pool-only warnings. Actual sample and partition counts are shown.
  If it notices possible answer encodings, row-order proxies, repeated lookups
  or constant inputs, it names the affected selected columns where available
  and requires explicit review before saving a budget. Warnings are not proof of
  leakage; columns are never silently removed.
- Numeric prediction calls `check_numeric_target` with the exact chosen numeric
  inputs, answer, and optional group. It checks types and repeated measurement
  rules and uses the native grouped split without silently aggregating or dropping
  repeated records. A failed check returns a bounded reason and numerical row
  location where available, not raw cell contents.
- One-step forecast calls `check_forecast_data` with explicitly chosen UTC or
  local-label basis, minute interval, comparison and final-review boundaries,
  and calendar-only or known previous-observation steps. No guessed dates or
  history. Shows eligible counts, unrecorded slots, and rows missing required
  history; these are not automatically imputed. Requires at least 8/4/4 eligible
  records. Earlier review outcomes may be inputs for later rolling predictions
  only when they are actually known.

Persist the complete native check envelope, bound to the current idea revision,
private source token, exact CSV SHA and explicit roles SHA. The page displays
aggregated counts/positions, not row contents or raw answer labels. Both audit
and plan revisions have independent fingerprints; a new check/plan compares
the exact previous check and plan under the desk transaction. Expensive native
checks happen outside the write lock, then the current source and prior
revisions are checked again before accepting the result. Two tabs cannot
silently replace a newer decision. Editing roles or selecting another source
makes the prior check and plan inactive. Modified saved check bytes fail closed;
the original record is not silently overwritten, and the person can re-review
roles to create a new check. These are trusted local records, not cryptographic
authentication against someone with unrestricted local write access.

The second explicit step saves a chosen answer budget (for a table) only inside
the native count range, or agreement to use all eligible earlier training
history (for one-step forecast). It keeps the reserved validation/final counts
and binds the exact check and private source revision, not a command string or
arbitrary file path. No training is authorized yet. A distinct start action and
actual own-file model export must still be connected.

**Actual evidence:** three files derived from the same real public snapshots
with arbitrary renamed columns and an ignored note column; native checks in
the installed loopback desk and a separate direct invocation on identical
owner-file bytes produced the same split fingerprints. Raisin 540/180/180
with budget80, Energy512/128/128 with budget80, Seoul5664/1464/1464 with history
1/24/168 and August/October boundaries. The two Python environments agreed
on all recorded non-version fields. Restart and stale plan/source refusal
proved; no model artifact created. New actual Chromium audit/plan flow pending.
These checks do not establish accuracy, generalization, or a SOTA claim. Five private-check, five private-source and eight web-desk targeted tests passed per Python. [Actual local HTTP evidence](results/web-desk-own-csv-check-http-2026-12-25.json).

## Train the exact reviewed private CSV locally

After checking the source and independently saving the learning budget, the
owner can explicitly select **确认自己的方案，开始本地训练**. The SQLite
acceptance transaction binds that exact idea, source, audit and plan, and only
one execution is accepted even by two desk instances. The worker replays the
native check, uses the existing classification, numeric or rolling forecast
recipe, and verifies the final report, manifest and model hash before the
guarded local publication. A stale source or plan cannot publish a current
result; an already running calculation may continue. No automatic retry or
fit on opening the desk. A process exit can leave the accepted record pending.
The current result is checked again on opening; model tampering is not treated
as success. The local model folder and fingerprint are visible; private ZIP
download is not yet implemented.

The [installed HTTP proof](results/web-desk-private-train-http-2026-12-25.json)
uses actual pinned public datasets transformed into fictional owner CSVs with
renamed fields and an ignored note. It runs all three actual fit routes on
Python 3.10 and 3.12. Same reviewed splits, counts and metrics in both;
not evidence of performance on unseen domains or SOTA. The final check is not
a source of model-selection feedback. Local manifests can include training
derived information; do not load untrusted pickles or share them blindly.

## Take home a model from your own table

For a verified finished private trial, the same local **下载我的模型（ZIP）**
button now exports the exact saved model, original manifest, usage instructions
and blank input or historical-time template. It uses the same checked ZIP
writer as the public-data route, but explicitly states that the source is the
owner's local table rather than inventing public dataset attribution. There
are no training tables, report, audit, plan, split arrays or desk records in
the archive. The model itself and manifest can retain training-derived
information, including class names and feature names.

The request binds the current idea, private source, exact plan revision and
fingerprint. It rejects unfinished, stale, changed, malformed or arbitrary-path
requests; the final current-selection check is performed after packaging.
The [installed HTTP evidence](results/web-desk-private-download-http-2026-12-25.json)
uses three public-data-derived fictional owner tables and two Python versions;
six ZIPs are reopened independently, predictions agree exactly with the native
local model, repeated downloads are byte-identical, and modified model files and
old selections are rejected. The original files remain untouched by download.
The prior browser CI reached both actual fits but retained the obsolete
one-model file count assertion; the new acceptance script expects and checks
one private and one public model rather than suppressing that check.

## Optional local discussion, without delegating decisions

A person can use the original deterministic desk without any language model.
For an explicitly trusted local llama-completion executable and local Qwen3
GGUF, launch:

```sh
agentic-automl desk --state-file my-research.sqlite \
  --discussion-backend /path/to/llama-completion \
  --discussion-model /path/to/local-qwen3.gguf \
  --trust-local-discussion --discussion-threads 2
```

These startup flags never ask the browser for an executable or model path and
do not download one. The executable is trusted software, not an OS sandbox.
The **一起想想** button explicitly requests one note for the current idea,
without sending raw data, starting training, or choosing the next answer.
The existing checked intent contract remains the source of truth. One SQLite
transaction accepts one note per exact saved idea revision, even from two
desk instances. Ordinary reopening does not run the model. An idea edit never
displays the previous note as if it belonged to the new question. If the model
is unavailable, incomplete or asks a second question, keep the original
discussion and fixed choices; there is no automatic retry. A stopped local
process can leave a pending note; the user can continue without it. The
advisory text is displayed literally, not interpreted as HTML or execution
instructions; a model can still give wrong advice.

This is a small optional advisory step, not an autonomous conversation or
evidence of superior training decisions. The real installed loopback test
uses the local Qwen3-4B GGUF and llama-completion. CI uses a clearly labeled
deterministic UI test double, including inert markup, so no model downloads or
remote providers are required there. The [previous real browser acceptance](results/web-desk-browser-ci-10-2026-12-25.json)
verified the owner's actual fit/download as well as the public path, zero
external requests and zero page errors. The current result card now correctly
labels completed private work and collapses already-reviewed source details.

[Actual local discussion proof](results/web-desk-local-discussion-http-2026-12-25.json):
the same Qwen3-4B note was produced in two installed Python environments
(61.8 and 48.7 seconds under concurrent CPU work). The user can continue
without waiting. The original question/goal are identical; duplicate and stale
requests refused; restart preserves the note. This is one invented idea, not a
user study or model quality benchmark.

### Continue in your own words

The optional discussion panel now supports three explicit free-text turns for
the current saved question. You may start with your own words rather than first
requesting an advisory note. Previous text and replies are passed as bounded
JSON data to the same trusted local model, not as executable instructions.
Each owner message is committed verbatim before the asynchronous reply, and
each turn is bound to the exact revision and prior turn count. Two old browser
tabs cannot overwrite or silently append the same turn; reload restores the
current discussion. If a model reply is interrupted, the owner's text remains.
A new idea/choice opens a new current question; notes for the prior revision
are retained locally but not presented as current. No notes are automatically
carried across revisions or interpreted as approval. The fixed choices and
training authorization remain separate.

The limit is explicit (three turns, at most 1,024 UTF-8 bytes per owner message,
bounded whole discussion prompt). A too-large prompt is refused before saving
rather than cutting out the person's words. A follow-up now uses a short
96-token response cap, distinguishes a process timeout from an unavailable
backend and a non-zero backend exit, and allows up to 150 seconds for slow
local CPU prefill. This is not a latency claim: the prior 160-token, 90-second
run returned two unavailable outcomes in 182 seconds under concurrent research
workloads, consistent with two deadlines; its old status did not distinguish
the cause. The user can keep
working instead of waiting; nothing retries automatically.

[Previous actual Chromium acceptance](results/web-desk-browser-ci-11-2026-12-25.json):
the fixture-generated advisory markup was shown literally, no browser requests
to it, no page errors, and both actual model training and portable-download
routes still passed. The next CI also tests the free-text turn, old tab,
literal owner markup, restored discussion and 360px layout using the same
explicitly fictional model fixture. Real local model inference is measured
separately from the browser fixture.

The discussion model still belongs to the owner's explicit local configuration.
A smaller alternative can be evaluated separately; it is not silently selected
or presented as an accuracy-equivalent optimization. Real model attempts under
concurrent CPU load retain their unavailable outcomes rather than being
discarded as if they succeeded.

[Measured free-text-turn evidence](results/web-desk-discussion-turns-http-2026-12-25.json):
with the 4B model, both bounded follow-up requests timed out under concurrent CPU
load (303.7 seconds combined), after the earlier two unavailable outcomes.
The owner messages, exact question, and original idea survived each case.
An explicitly selected, official Qwen3-0.6B Q8_0 checkpoint produced both
notes in 54.1 and 69.4 seconds in two installed environments; the texts were
identical. Its second note largely repeated the first and failed to concretely
address missing records; this does **not** establish equivalent quality.
The product has not silently changed its model selection. Improving relevance
and latency remains work, not a claim that discussion is finished.

### Keep owner's earlier words visible

When you explicitly save a new discussion turn, the desk also binds that
revision to the fingerprint of the exact original idea and the question at
that time. After choosing an answer, you can reopen the earlier **之前留下的补充**
inside the original-idea card. It displays the owner's latest twelve
historical notes with their earlier question, not a new model decision.
Other original ideas cannot see these notes. A same-text return to an earlier
idea may show its history, labeled historical. Previous notes are not
automatically placed into any current model prompt, treated as permission, or
used to train. Older records from before this explicit binding existed are
not guessed into the history. No existing note is deleted.

### Measured prompt experiment, not an accepted optimization

The [paired Chinese discussion probe](results/discussion-relevance-probe-2026-12-25.json)
tested a localized system prompt with the newest owner concern separated from
historical context, against the prior exact prompt and same official
Qwen3-0.6B Q8_0 model. Four invented cases (one known development case, three
new exploratory cases), fixed 96-token generation cap, seed 43, two CPU
threads, alternating order. All eight calls produced complete text, but
neither prompt fully met any of the four predeclared concrete relevance
criteria. The new prompt frequently paraphrased the owner rather than adding
useful reasoning. The old prompt also invented a measurement assertion in one
case. The shorter Chinese prompts happened to generate in less total elapsed
time in this small concurrent-load probe; that is not a same-quality speed
improvement. **The experimental prompt is not enabled in the product.** Its
exact code, raw replies and adjudication remain reproducible for further
research. A more substantial method, rather than merely shortening the prompt,
is needed to reach useful discussion quality.

The [previous real browser run](results/web-desk-browser-ci-12-2026-12-25.json)
passed on desktop and mobile: actual training/download, persisted free text,
refused stale submission, and inert owner/model HTML-like markup. Its model
text is an explicitly fictional UI test fixture, not a model-quality test.

[Installed owner history test](results/web-desk-owner-history-http-2026-12-25.json):
two real local discussion turns with the same Qwen3 checkpoint on each of
Python 3.10 and 3.12. Both owner messages survived the explicit choice of a
new question, unrelated idea displayed no history, and old notes did not
become model input or start training. The local model's same weak text was
retained, separately from the history feature; changing concurrent CPU load
means the new elapsed times are not a measured algorithmic improvement.

### Train a private text classifier, review its result and take it home

Choose a category answer and text input, confirm the idea, then select
a local UTF-8 CSV up to 2 MiB. Specify one column containing the actual
text, one containing recorded answers, and optionally one identifying
the collection source. Other columns are ignored. At this stage the
browser **only audits**, using the existing native `check-text-data`
recipe; importing or auditing does not prepare a split or authorize a fit.

Decide whether original formatting matters (preserve it or explicitly
choose NFKC/case folding/whitespace normalization). You may name an
existing collection to reserve for a future review, or leave it blank;
the latter does not choose a random split for you. Both raw and
normalized repeat/conflict counts are shown, including cross-source
overlap, even if you choose verbatim. Missing answers are counted.
Nothing is deleted automatically. Raw text, answer values, ignored
notes and other collection names do not return to the browser. The
name you explicitly enter for review remains in the local audit.

Once the audit is clear, draft the trial by explicitly choosing the
number of existing labelled training and validation texts per category.
If you have not reserved an entire collection for review, also choose
a per-category review count; the same-table review may share sources
with training. Decide whether to exclude entire normalized groups
that cross collections and whether to retain one original text from
each consistent within-source repeat group. Neither is checked by
default, and missing or conflicting answers require review. A draft
that would use too many training records or exceed the native character
limit is refused. There is no automatic smaller budget or deletion.
The exact native `draft-text` replay, aggregate counts and partition
fingerprint are persisted; changes to the audit make the old draft
inactive. Original bytes stay intact. Saving the plan does not start training.
Confirm it separately to fit the native text classifier locally. Three fixed
recipes compete using validation only; the selected model is then measured
once on the reserved records against a constant-category reference. A second
submission of the same plan is refused. Reopening the desk checks the model,
manifest and approved draft before offering an aggregate score or download.

The ZIP includes the fitted model, its manifest, a one-column input template
and instructions for `predict-text`. It does not include the original table,
review report or example rows. The model vocabulary and manifest's category
names may still disclose information: inspect before sharing, and only load
your own trusted Joblib file in the recorded environment.

In the real installed HTTP smoke on UCI Sentiment Labelled Sentences
(3,000 entries, official archive SHA pinned, CC BY 4.0), both selected
source counts and both normalization statistics match native CLI replay
exactly. One repeated normalized text group crosses the reserved IMDb
source, which the verbatim check alone would miss. With explicit repeat
choices, 2 crossing and 20 additional repeat records are excluded from
the draft only. The reviewed plan retains 1,822 preparation pool
records, 160 validation, 996 reserved review, and proposes learning
from 480 (240 per category). The separately replayed partition
fingerprint matches the native CLI. On Python 3.12 the fitted word logistic
model answered 636/996 reserved IMDb records correctly (63.86% vs 50.00%
for the constant reference). The 72,944-byte ZIP produced the same two
fresh predictions as the original model. Reload and tamper checks were
performed separately. This one development dataset does not establish
general text quality, user acceptance or a leaderboard result. See
[the installed HTTP receipt](results/web-desk-private-text-fit-http-2026-12-25.json)
and `scripts/smoke_web_private_text.py` for reproduction.

### Decide what counts as useful before choosing data

For a supported table, text, numerical or rolling forecast idea, optionally open
**想先说说什么算有帮助？（可选）** when reviewing the idea. Leave your own
words about the actual purpose and, if useful, an explicit threshold: the
average of separate per-category correct rates for classification, or mean
absolute error in the answer's units for numerical/forecast trials. Neither is
required. The condition is saved on the current local idea revision and may be
edited until a source is selected. Old revisions, conflicting concurrent edits
and attempts to revise the condition after selecting a source are refused.

When a completed native run has a verified final-review result, the desk
compares its unrounded metric with the earlier threshold. This is not a model
selection rule, a guarantee about new data or an instruction to retrain. The
owner decides whether the real-world purpose described in words was achieved.
The private note and threshold stay in the local desk database, not the portable
model. Modifying an idea requires reviewing the condition again. The ephemeral
image workflow and unsupported routes do not use this persistent feature.

### Before you have numerical answers

If you already have numerical inputs but have not measured the answers, choose
the blank-answer direction while discussing the idea. Select the original CSV
(up to 2 MiB) and explicitly review the header, column purposes, grouping and
three answer budgets. The desk uses the native measurement planner to keep
learning, comparison and final review separate, including whole source groups
when you identify them. It never invents labels or chooses a budget for you.
The optional representative selection uses only existing learning-pool inputs.

The plan itself does not train or download a file. An explicit second action
downloads `trialplot-measurements.zip`, containing the native plan, the
requested worksheet, its proof and a guide. The worksheet includes only
requested input values and blank answer cells: not ignored fields, groups or
the learning/review roles. Its input values can still be private. Keep both
the unchanged original CSV and the original ZIP; extract and fill only the
answer column of `measurements.csv` using actual measurements.

When you return to the same idea, choose the original CSV, exported ZIP and
filled worksheet. Confirm that the answers are actual measurements in the
same units. Native replay checks the candidate fingerprint, split, exact
worksheet rows, unchanged inputs and finite supplied answers; partial fills are
allowed. It shows recorded/missing counts and missing record numbers without
answer values. The local desk does not persist raw files; refreshing requires reselecting the files.
Even all answers being present does not establish their correctness or authorize training.

Only after all requested answers are verified does **确认全部真实答案，开始本地训练**
appear. This separate action replays the original candidate, unchanged ZIP and
filled worksheet and requires the exact current check, plan and answer fingerprints.
It fits only the reserved learning answers, selects using the reserved comparison
answers, and reports mean error on the reserved final review alongside the median
training-answer reference. No new measurements or reshuffling occur. A partial,
changed or stale setup is refused; the same verified snapshot cannot be submitted
twice in one idea session.

The owner can download the verified numerical model and matching manifest,
prediction input template and guidance. The ZIP contains no original table,
worksheet, split arrays or report; model weights can still retain training-derived
information and field names. Only load trusted locally generated Joblib files.
Use the native `predict-numeric` command in a matching environment. The model is
held only in local server memory: download before changing the idea or stopping
the program. The final review is not a guarantee of new data accuracy or a reason
to automatically retrain.
