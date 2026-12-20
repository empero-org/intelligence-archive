# TokenMonster — What a Better Tokenizer Buys You

*Archive note: original synthesis for the Intelligence Archive,
2026-12-20. No upstream code is vendored; see `PROVENANCE.md`.*

## The run

On 2025-01-20, Alex Andonov (`@alexjc`) reported a **2.77-minute**
run to ≤ 3.28 validation loss on FineWeb with 8× H100 — faster than
the official speedrun record of the time (2.933 min, record #21).
Eight run logs were committed in `alexjc/nanogpt-speedrun` (commit
`5212caca3b5f`): final calibrated val losses 3.2756–3.2816 (mean
3.2779), train times 166,318–166,552 ms (mean ≈ 166,436 ms =
**2.774 min**), 1,393 iterations, 8× H100 80GB HBM3.

## The argument: vocabulary size, not data efficiency

TokenMonster's speedup is **not** data efficiency. Its tokenizer
achieves the same bytes-per-token with a much smaller vocabulary:
**28,416 tokens vs. the speedrun's padded GPT-2 vocabulary of
50,304** — about 43.5% smaller. A smaller vocabulary means fewer
parameters and FLOPs in the embedding table and `lm_head`, which
dominate a small model's cost. The code sets `val_ratio = 0.99011`
("equivalent token density … to that of GPT-2") and keeps
`val_tokens = 10485760` ("fewer tokens but equivalent text"), so
the comparison is on equal text, not equal token count. The
vocabulary (`english-28416-balanced-v1`, dict of 28,415) is pinned
by SHA-256 in commit `e512cce6bbf9`.

## Why it is not a speedrun record

The speedrun's first rule forbids modifying the train/validation
data pipelines — "just don't change the underlying streams of
tokens." Retokenizing FineWeb changes the token stream, so the
run is officially outside the rules and is listed upstream only as
a *notable run*. The maintainers' verdict: "technically outside
the rules … train/val tokens must be kept fixed."

## Why it still matters

TokenMonster is a clean demonstration that **tokenizer design is a
first-order systems lever** for small models: at GPT-2-small scale,
the embedding/head dominates the parameter and FLOP budget, so
halving the vocabulary is worth more than many architecture
tricks. Any fixed-token benchmark understates this lever by
construction — which is precisely why the rule exists, and why
the run is worth archiving separately.

## Caveats

- The exact bytes-per-token figure for the 28,416-token vocabulary
  was not verified in a fetched source; the equivalence claim rests
  on the code's `val_ratio` constant and the upstream README's
  description.
- Log-verified numbers above come from re-reading all 8 committed
  logs (2026-12-20 audit).
