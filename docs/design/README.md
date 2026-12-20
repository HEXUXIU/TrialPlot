# TrialPlot design drafts

These are stills, not working screens. Examples are fictional and buttons have no action.

## First session · phone

![Narrow phone design: the project board shows status, a local-only decision, and an idea saved for later.](first-session-mobile.svg)

At 360 pixels, the three things worth seeing are what is happening, what the coordinator needs decided, and what can wait. Project progress reads like a short list on the table. The third card keeps a new idea out of the running plan.

The proposal asks only to prepare a local shortlist of rows for review, not to start training. The copy gives the reason, says exactly what will happen, and says that the file stays local. A person can leave the decision untouched and return later. No timer, notification badge, or urgency color. Every status is written out next to its marker.

The draft was inspected at 2×. Representative foreground/background contrast ratios: muted text on paper 6.32:1, muted text on sage 6.07:1, action label 7.69:1. These are checks on the drawing, not accessibility conformance or user-test results. A working implementation would still need the [first-session acceptance checks](../vibeml-usability-gate.md#score-what-matters).


## Model review · desktop

![Static desktop design: the owner reviews an unseen example and can choose to keep a local copy.](review-takeaway.svg)

The review starts with the person's own goal. It compares one prediction to the recorded outcome and says plainly why one hit cannot tell us how often the model misses damage or flags an ordinary return. This draft does not stand in for a representative evaluation; a working screen would need to show goal-specific mistakes across all relevant held-out examples, including failures.

The coordinator offers a local bundle only after confirmation, with no upload or deployment. This story uses fictional return notes to demonstrate the interaction, not a supported input format or shipped export flow. The present CLI trains on numeric CSV features.
