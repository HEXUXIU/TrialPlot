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
not training. Unsupported goals stay open for exploration. Source
selection, data preparation, proposal execution, prediction and
model export are still available through the local CLI but have not
yet been wired into this first browser slice. The fixed explanatory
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
reach the loopback port. Thus local browser rendering, visual
judgment, mobile overflow, keyboard focus and reduced-motion
behavior are not yet verified. The separate browser CI workflow
runs the real installed UI with Playwright on an ephemeral runner,
using only invented ideas and fictional screens as test artifacts.
It tests desktop and 360px mobile interaction, reload, stale second
tab, keyboard focus, reduced motion, target heights, and no external
requests. It has been added, not yet verified. No public web service
or user data involved.

These scripted checks are not a human usability study. Further work
will wire the real source and model trial flows, then assess whether
beginners can reach an exportable model without ML expertise.
