# GPT-2 Medium Benchmark — Pretraining a 350M Model on 8× H100

*Archive note: original synthesis for the Intelligence Archive,
2026-12-20. No upstream code is vendored; see `PROVENANCE.md`.*

This is the nanoGPT speedrun's Track 2, documented here as its own
topic: the GPT-2 Medium scale (350M parameters, 16 layers, 1024
dim, 8 heads) instead of GPT-2 Small. The task is the same shape as
Track 1 — reach a fixed validation-loss target on fixed FineWeb
data, on 8× H100 — but the target is **≤ 2.92** (GPT-2 Medium
parity, per Karpathy's `llm.c` baseline) and the baseline was
**5.8 hours**.

## Current best

**Record #18: 17.35 minutes** (run date 2025-12-31; PR #188 merged
2026-01-01). Log-verified on two committed runs, both 4,740 steps:
val loss 2.9165 / 1,041,071 ms and 2.9166 / 1,041,483 ms. It was the
first record to break the 2.919x plateau that held records #9–#17,
achieved by a bulk transfer of short-track features (batch ramp to
524,288 tokens, window ramp to 23, MTP schedule, backout at layer
11, second input embedding, five value embeddings) rather than a
single new idea.

## Record progression (18 records)

| # | Time | Date | What changed |
|---|---|---|---|
| 1 | 5.8 h | 2024-05-28 | `llm.c` 350M baseline |
| 2 | 29.3 min | 2025-01-18 | Scale up the Track-1 speedrun |
| 3 | 28.1 min | 2025-02-08 | Standard weight decay |
| 4 | 27.7 min | 2025-02-14 | Tuned Muon Newton–Schulz coefficients |
| 5 | 27.2 min | 2025-03-06 | LR cooldown 40% → 60% |
| 6 | 25.95 min* | 2025-03-25 | 2× MLP wd, QKV norm, all_reduce/opt-step overlap |
| 7 | 25.29 min | 2025-04-16 | Remove FP8 head; ISRU softcap; sharded mixed-precision Muon |
| 8 | 24.50 min | 2025-04-22 | Cubic window-size schedule, 2× max window |
| 9 | 24.12 min | 2025-08-28 | Three → five value embeddings |
| 10 | 24.07 min | 2025-09-11 | Second input embedding (`embed2`) |
| 11 | 23.45 min | — | Torch 2.7 → 2.10.0.dev (see caveats) |
| 12 | 23.28 min | 2025-09-16 | **Snoo** outer optimizer |
| 13 | 23.14 min | 2025-09-17 | **EMA wrapper / update smoothing** on Muon |
| 14 | 23.08 min | 2025-09-30 | Combine Snoo + EMA |
| 15 | 23.03 min | 2025-10-04 | **Backout**: layer-11 output added before `lm_head` |
| 16 | 22.99 min | 2025-11-02 | **Smear-MTP** |
| 17 | 22.98 min | 2025-11-12 | Remove redundant mask op (−220 ms claimed) |
| 18 | **17.35 min** | 2025-12-31 | Bulk transfer of short-track features |

## Techniques distinctive to this scale

- **Snoo** (#12): an outer optimizer wrapping inner Adam+Muon over
  all parameters. Every 28 steps it restores a snapshot, takes one
  fused Nesterov-SGD step on the difference (lr 0.68, momentum
  0.37), and re-snapshots. Used only in #12–#16; dropped in #18.
- **EMA / update smoothing** (#13): EMA on Muon gradients and on the
  Newton–Schulz update, coefficient 0.5 → 0.2 over the first 3,000
  steps. Also only in #13–#16.
- **Backout** (#15): the 12th layer's output is added (normalized,
  with learned λ) just before `lm_head`. Retained in #18.
- **Second input embedding** (#10): a second, normed embedding added
  at every block through learned lambdas — slower per step, but
  fewer steps overall.
- **`coordinate_descent_tuning` exception**: the main rules ban
  extra inductor/compile flags, but allow
  `torch._inductor.config.coordinate_descent_tuning` for this track
  only. (Audit note: it was on in several early records, off in
  #3–#5, and off again in #18 — the author's run configuration,
  not the table's "after record 6" note.)

## Caveats — read before citing the table

A log-level audit (2026-12-20) found the README table is not
fully self-consistent:

- **#17's committed log is 24.93 min** (old config, 5,960 steps) —
  slower than #16 and not cumulative on it. Only the −220 ms
  micro-optimization delta is log-verified; the 22.98 min table
  time has no committed evidence.
- **#9–#14 table times** do not match either the single committed
  log or the multi-run means in their record READMEs (largest gap:
  #10, table 24.07 vs 23.46/23.54 verified).
- **#11 is a ghost row**: no log, no record directory, no date or
  contributor; the torch version it claims does not appear in any
  log until #18.
- Early records (#2–#8) have a single committed log each, so the
  repo alone does not prove the p<0.01 mean ≤ 2.92 requirement.

The full audit is summarized in `PROVENANCE.md`. For the most
reliable numbers, cite #18 (two logs) and the log-verified column
in the audit.
