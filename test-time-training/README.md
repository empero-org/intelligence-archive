# Test-Time Training — Parameter Nudging at Validation

*Archive note: original synthesis for the Intelligence Archive,
2026-12-20. No upstream code is vendored; see `PROVENANCE.md`.*

## The experiment

In January 2026, Sam Acqua proposed "test-time training" for the
nanoGPT speedrun (PR #205, 2026-01-23, closed unmerged): during
final validation only, split each sequence into 512-token chunks,
evaluate the loss on a chunk *before* updating on it, then take one
Adam-only gradient step on that chunk (NorMuon frozen, model and
optimizer reset per sequence). The motivation: over a third of
validation sequences exceed the 1,664-token training window, so
per-document adaptation should help the later positions.

Claimed effect: 1,600 → 1,570 steps (−3.4 s), with 5 runs at mean
loss 3.2776 / mean time 95.6916 s (a post-fix comment reported
3 runs at 3.2771 / 95.5110 s). The maintainers' later gloss calls
this "parameter nudging".

## Why it was rejected

The maintainers agreed the construction was a valid probability
model — the loss on each chunk is evaluated before any update on
those tokens. It was rejected on integrity and cost grounds:

- **Untimed backward passes on the evaluation set**: "train for
  100s, then keep training on the test data but don't time that
  part" — the evaluation took ~2 extra minutes per run ("hundreds
  of extra dollars" for competitors).
- Any cap on eval-time compute would invite hacky per-sequence
  allocation.

The current upstream README states the rule plainly: "While
technically a valid probability model, we are not allowing untimed
backward passes."

## The general lesson

Test-time training / per-document adaptation is a legitimate
research direction (it is how some models handle long documents),
but in a *timed* benchmark it changes what the timer means. A
benchmark that times only training while allowing unbounded
evaluation-time adaptation is measuring a different thing than
"how fast can you train". The speedrun's rejection is a boundary
definition, not a verdict on the technique's quality — the
reported −3.4 s / 30-step gain at fixed loss was real within its
own accounting.

## Caveats

- The PR was closed unmerged; its numbers are the author's
  reported stats, not a certified record.
- "Parameter nudging" is the maintainers' term; the PR itself is
  titled "New Record: Test-Time Training".
