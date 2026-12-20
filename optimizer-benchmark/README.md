# Optimizer Benchmark — Fewest Steps to ≤ 3.28, Fixed Everything Else

*Archive note: original synthesis for the Intelligence Archive,
2026-12-20. No upstream code is vendored; see `PROVENANCE.md`.*

## The benchmark

The nanoGPT speedrun's Track 3 inverts Track 1: instead of
minimizing wall-clock time by any means, it minimizes **step
count** by improving the optimization algorithm — "methods that
are slow in terms of wallclock are perfectly OK." Architecture,
dataset, and batch size are fixed; only the optimizer,
hyperparameters/schedules, and initialization may change. One
forward-backward pass per step maximum; target < 3.28 validation
loss, with a statistical rule: `(3.28 − avg_loss) · √num_runs ≥
0.004` (one-sided z-test, σ = 0.0013, p < .001).

## The fixed setup

- Data: FineWeb 10BT (`fineweb_train_*.bin` / `fineweb_val_*.bin`),
  `val_tokens` = 10,485,760.
- Batch: 524,288 tokens/step (microbatch 64, sequence length
  1,024).
- Architecture: 12 layers, 768 dim, 6 heads, untied embeddings,
  RMSNorm, half-truncated RoPE, QK-RMSNorm, ReLU² MLP, logit
  softcap 15. Speedrun extras (value embeddings, skip lambdas,
  Triton kernels, local-global attention) were deliberately
  removed; RMSNorm gains/biases restored.

The baseline is "tuned Muon + aux AdamW" (result #36): 3,250 steps.

## Current best

**Record #46: 2,690 steps** (2026-06-19, PR #328, merged
2026-06-21). Independently recomputed from the 8 shipped logs:
mean `val_ema` loss at step 2,690 = **3.278329**, passing the
statistical rule (0.00473 ≥ 0.004) where step 2,685 fails
(0.00387).

⚠️ The 2,690 figure uses an **eval-only Tail-EMA readout**
(`θ_eval = 0.4·θ + 0.6·EMA(θ)`, τ = 150, from step 2,400,
embedding excluded). The raw crossing of the same runs is
**2,735 steps** — seed 0 at step 2,690: raw `val_loss` 3.28208
vs `val_ema_loss` 3.27795.

## What the winning stack looks like

The current record is a **SOAP-Muon stack**, not a single
optimizer:

- **Core**: Muon (momentum + Newton–Schulz orthogonalization) on
  all hidden 2-D matrices, with **SOAP row/column covariance
  preconditioning before orthogonalization at `precondition_frequency=1`** —
  every step, prohibitively slow for wall-clock tracks, free here.
- **Geometry guards**: u/w-floor (generalized to per-output-row
  RowFloor), radial brake / radius pin, post-pin Cautious Weight
  Decay 0.025.
- **Schedule**: PowerCool power-law LR; momentum 0.85 → 0.95 →
  0.85; EMA-Nesterov lookahead wrapper.
- **Init**: zero-init projections, depth-scaled `mlp.fc`,
  Rademacher RMSNorm gains.

Cost: ~3.68 s/step (≈ 9,900 s to step 2,690 on 2×A40) — roughly
three orders of magnitude more wall-clock per step than Track 1,
trading it for −560 steps vs. the tuned baseline (a 20.8% step
reduction).

## Progression (world records only)

| # | Steps | Date | Key change |
|---|---|---|---|
| 1 | 3,600 | 2026-04-26 | Muon + aux Adam |
| 3 | 3,500 | 2026-04-26 | Muon lr/wd retune |
| 5 | 3,325 | 2026-04-30 | MuonH (hyperball) |
| 9 | 3,250 | 2026-04-29 | NorMuon + u/w-floor |
| 11 | 3,225 | 2026-05-01 | + Contra-Muon |
| 13 | 3,210 | 2026-05-04 | + MuLoCo outer Nesterov |
| 14 | 3,150 | 2026-05-04 | + SOAP-Muon on MLP |
| 16 | 3,125 | 2026-05-05 | + SOAP on attention (trust gate) |
| 20 | 3,030 | 2026-05-09 | + PowerCool schedule, Soft-Muon blend |
| 29 | 2,990 | 2026-05-11 | + radial brake |
| 30 | 2,930 | 2026-05-14 | + Aurora polar on `mlp.proj` |
| 38 | 2,900 | 2026-05-20 | late-training / reference-interp techniques |
| 40 | 2,890 | 2026-05-22 | + EMA-Nesterov wrapper |
| 41 | 2,875 | 2026-05-23 | + Circuit-Muon V/O coupling |
| 44 | 2,750 | 2026-06-10 | **SOAP-Muon on all hidden matrices** |
| 45 | 2,720 | 2026-06-12 | + final-step EMA blend |
| 46 | **2,690** | 2026-06-19 | + RowFloor + post-pin Cautious WD |

Non-record accepted entries include Adam (5,625 steps), Shampoo
(4,100), and SpectralDescent (8,225) — useful baselines showing
that step-efficiency is not the same as wall-clock efficiency.
Several `(!)` records are explicitly *not* pairwise-significant
vs. their predecessor (e.g. #11 p = 0.69, #16 p = 0.34): they
passed the < 3.28 test at fewer steps, not proven better
algorithms.

## Caveats

- The upstream README itself notes several record #46 components
  are unproven individually (PowerCool and the final momentum
  cooldown likely do little; attention SOAP trust gate unproven).
- The Tail-EMA readout is eval-only; raw-loss crossing is 2,735
  steps. Quote both.
- Unmerged Track-3 PRs may beat 2,690 steps; unverified.
