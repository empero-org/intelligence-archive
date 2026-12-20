# NanoGPT Speedrun — Record History (Track 1)

*Archive note: original synthesis for the Intelligence Archive,
2026-12-20. `records.csv` is a mechanical transcription of the upstream
world-record table (see `PROVENANCE.md`); the prose here is original.*

## The shape of the story

The Track 1 task — ≤ 3.28 validation loss on FineWeb with 8× H100 —
went from **45 minutes** (the `llm.c` GPT-2 small baseline, 2024-05-28)
to **0.665 minutes (39.9 seconds)** (record #92, 2026-08-30). That is a
roughly **68× speedup**, achieved almost entirely by changing the
algorithm and systems stack while keeping the data and the loss target
fixed. The current record also uses under 330M training tokens, versus
10B for the baseline.

The record table at verification contained 92 numbered records (94 rows,
because record #21 was re-timed twice under the new timing rules). The
pace accelerated sharply in two waves: the Muon era (Oct 2024) and the
long-context / FP8 / distributed-systems era (Nov 2024 – 2025), with a
second cliff in August 2026 when record #92 cut the time nearly in half
(1.13 → 0.665 min) via sampled softmax, a sharded hashed n-gram table,
the ANVIL optimizer, and full CUDA-graph capture.

## Milestones

| Record | Time | Date | What changed (upstream description) |
|---|---|---|---|
| 1 | 45 min | 2024-05-28 | `llm.c` baseline |
| 2 | 31.4 min | 2024-06-06 | Tuned learning rate & rotary embeddings |
| 3 | 24.9 min | 2024-10-04 | Introduced the Muon optimizer |
| 5 | 15.2 min | 2024-10-14 | Pad embeddings, ReLU², zero-init projections, QK-norm |
| 9 | 8.2 min | 2024-11-06 | Value & embedding skip connections, momentum warmup, logit softcap |
| 12 | 5.03 min | 2024-11-19 | 1024-ctx dense causal attention → 64K-ctx FlexAttention |
| 20 | 2.992 min | 2025-01-16 | Merged QKV, long-short attention, batched Muon, lower Adam epsilon |
| 21 | 2.933 min | 2025-01-26 | Reduced batch size |
| 29 | 2.731 min | 2025-09-03 | Flash Attention 3, 2048 max_doc_len, window-size schedule |
| 38 | 2.476 min | 2025-09-29 | Polar Express (replacement for Newton–Schulz) |
| 41 | 2.345 min | 2025-10-24 | NorMuon |
| 51 | 2.075 min | 2025-12-19 | Re-tie embedding to `lm_head`, re-tune FP8 scales |
| 53 | 1.988 min | 2025-12-22 | Multi-token prediction, untie embed/`lm_head` at 2/3 training |
| 62 | 1.655 min | 2026-01-19 | Bigram hash embedding |
| 66 | 1.595 min | 2026-01-31 | PyTorch 2.10 |
| 72 | 1.496 min | 2026-02-10 | Minimum-LR increase, max-seq-length schedule |
| 81 | 1.363 min | 2026-04-22 | MUDD skip connections |
| 85 | 1.271 min | 2026-05-27 | MUDD gates, lightweight dynamically composable MHA |
| 89 | 1.23 min | 2026-07-17 | MLP down-projection in FP8 with delayed scaling |
| 90 | 1.13 min* | 2026-08-03 | 128→96-dim QK, fused QK-norm/RoPE/key-offset, FP8 QKV + MLP backward |
| 91 | 1.126 min | 2026-08-06 | Mask logits for infeasible token continuations during validation |
| 92 | **0.665 min** | 2026-08-30 | Sampled softmax, full FP8 MLP, 84.6M-row hashed n-gram table, ANVIL optimizer stack, depth reduction + mixed-width QK, full CUDA-graph capture |

Full data for all 94 rows (including the two re-timings of record #21):
see `records.csv` in this folder.

\*Record #90: the README table says 1.13 min, but the record's own
README and merge commit report a measured mean of **1.1682 min**
(70.094 s, n=4). Use 1.168 min; the CSV preserves the README-table
value as transcribed, with this discrepancy flagged here.

## Log-verified values (spot-checked against run logs)

A second research pass read the upstream run logs directly for a
sample of records. Where a linked single log differs slightly from
the README table, the difference is a pool mean vs. a single run:

| Record | README time | Log-verified val loss | Log-verified time |
|---|---|---|---|
| 5 | 15.2 min | 3.2741 | 910.546 s |
| 9 | 8.2 min | 3.2791 | 493.742 s |
| 12 | 5.03 min | 3.2783 | 301.825 s |
| 14 | 4.41 min | 3.2777 (mean, n=40) | 264.608 s (sample log) |
| 19 | 3.142 min | 3.2770 | 188.512 s |
| 20 | 2.992 min | 3.2785 | 179.527 s |
| 21 | 2.933 min | 3.2808 (single log, above gate) | 176.003 s |
| 29 | 2.731 min | 3.2755 | 163.621 s |
| 41 | 2.345 min | 3.2783 | 140.525 s |
| 53 | 1.988 min | 3.2783 | 119.694 s |
| 62 | 1.655 min | 3.2770 | 98.031 s |
| 81 | 1.363 min | 3.2780 (mean, n=10) | 81.9146 s |
| 90 | 1.13 min* | 3.274725 (mean, n=4) | 70.094 s |
| 92 | 0.665 min | 3.27731 ± 0.00099 (n=18) | 39.914 s |

Not verified from logs: record #3 (Muon, 24.9 min — upstream lists
"none" for its log; README + announcement only) and the wall times
for records #1–#2 (final losses appear in logs, times are
README-only). Record #21's single log sits above the 3.28 gate;
it pre-dates the current p<0.01 pool rule and was re-timed to
2.997 min under the new timing protocol.

## The current record in detail

Record #92 (PR #360, by Deven Pietrzak, merged 2026-09-28) reports:

- **39.914 ± 0.120 s** wall-clock (training section), 18 runs, vs.
  73.889 ± 0.137 s for record #89 on the same machine — a −46.0% / 1.85×
  improvement.
- **Final validation loss 3.27731 ± 0.00099**, p = 9.4e-10 against the
  3.28 threshold.
- Ablation (mostly n=2, author's estimates): sampled-softmax training
  loss +8.40 s, hashed n-gram embeddings +7.05 s, ANVIL optimizer
  +5.08 s, full-stack FP8 +4.96 s, mixed-width attention +3.82 s,
  training-step graph capture +2.99 s, sparse gradient comms & data
  loader +1.20 s, MUDD residual mix +0.48 s — total +33.98 s.

The PR author notes one leg's raw logs were lost when a rented pod
expired; the result is included in the statistics and footnoted in the
record's `statistics.md`. The run logs and the full record README live
upstream at `records/track_1_short/2026-08-30_ANVIL2/`. The record
trained for 1,194 steps on 8× H100 80GB HBM3 (single node, driver
580.95.05, PyTorch 2.10.0+cu128). Note that upstream HEAD
(`4ea6b93`) is a *post-record* refactor, not the record itself; do not
cite HEAD as the 39.9-second configuration.

## Track 2 (GPT-2 Medium) at verification

Target ≤ 2.92 on 8× H100, from a 5.8-hour `llm.c` baseline (350M
parameters). Latest listed record: **#18, 17.35 minutes (2025-12-31)** —
"Bulk transfer short track features". Full Track 2 table: upstream
README, same pinned commit.

## How to verify any row

1. Open the upstream README at the pinned commit
   (`4ea6b937337a4889b8cfe3f38a93d120048d8f71`) and find the record.
2. Follow its **Log** link — each run log embeds the full source of the
   trainer at that point, so the record is self-contained evidence.
3. For records from #27 onward, the **PR** link shows the exact diff
   that produced the record.

Times before and after record #21 are not directly comparable (timing
protocol change; see `nanogpt-speedrun-task`).

## Notable runs outside the rules

The upstream README also documents runs that do not count as records:
AlexJC's 2.77-minute TokenMonster-based run (2025-01-20) — faster, but
it changed the tokenizer, reducing vocabulary size while preserving
bytes-per-token — and Sam Acqua's test-time-training "parameter
nudging" (2026-01-23), which performs per-document updates on the early
part of each document. Both are excluded under the fixed-data / no
untimed-backward rules respectively.
