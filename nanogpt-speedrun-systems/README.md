# NanoGPT Speedrun — Systems and Precision Techniques

*Archive note: original synthesis for the Intelligence Archive,
2026-12-20. No upstream code is vendored; see `PROVENANCE.md`.*

Speed is not only architecture. In the later records, most gains came
from making the same mathematics run faster on 8× H100: lower
precision, fused kernels, communication overlap, and avoiding
recomputation. This folder covers those levers.

## Precision

- **bfloat16 activations** — record #10 (2024-11-08, 7.8 min), with
  bf16 cross-entropy during training in record #37 (2025-09-27) and
  bf16 attention/MLP weights in record #57 (2026-01-04).
- **FP8 `lm_head`** — record #19 (2025-01-13, 3.142 min), with offset
  logits, LR decay to 0.1, and later asymmetric logit rescaling
  (record #54, 2025-12-26).
- **FP8 everywhere else** — FP8 MLP forward/backward and QKV
  projections (record #90, 2026-08-03); FP8 MLP down-projection
  (record #89, 2026-07-17); full-stack FP8 in the current record
  (#92). FP8 was the single biggest precision lever after the
  attention changes: PR #360 attributes +4.96 s to full-stack FP8.
- **Mixed-precision Muon** with interweaved Adam/Muon updates
  (record #57).

## Kernels and compilation

- **FlexAttention** (record #12, 2024-11-19) then **Flash Attention 3**
  (record #29, 2025-09-03); the current record uses a patched
  FlashAttention-3 build (`devenpzak/flash-attn3-12864`) requiring a
  CUDA 13 runtime.
- **Fused Triton kernels**: ReLU² MLP step (record #59), softcapped
  multi-token-prediction cross-entropy (record #60), symmetric matmul
  for Muon (record #27), fused QK-norm/RoPE/key-offset (record #90),
  cross-entropy forward/backward fusion (record #79).
- **CUDA-graph capture** of the whole training step, optimizer, and
  FP8 weight refresh (record #92; +2.99 s in the PR ablation).
  `torch.compile` is still used, but extra inductor/compile flags are
  banned by the rules, and first-run compile adds ~7 minutes of
  untimed latency.

## Distributed training

The 8-GPU setup makes communication a first-order cost:

- **Distributed Muon** — record #6 (2024-10-18, 13.1 min).
- **Gradient all-reduce → reduce_scatter**, faster gradient
  all-reduce, and overlapping compute with gradient communication
  (records #22–#24, May 2025).
- **Asynchronous data loading** (record #33, 2025-09-15) and sparse
  gradient communication for the bigram table (record #71,
  2026-02-06).
- The current record's hashed n-gram table is **sharded across GPUs**
  with only touched rows exchanged and updated — the PR author
  reports this made embedding-table cost almost invariant to table
  size (a 1/4-size table saved only 0.17 s), which is what made the
  84.6M-row table affordable.

## Schedules and data handling (systems-adjacent)

- **Batch-size schedule** (record #46, 2025-11-29) and **max sequence
  length schedule** (record #72, 2026-02-10). Upstream config values
  (verified read-only): batch units 8 → 16 → 24 → 20 (taper) → 8;
  sequence lengths 896 → 2048 → 3072; attention windows (short, long)
  in 128-token blocks growing (1,3) → (3,7) → (5,11) → (6,13).
- **Cautious Weight Decay** (record #43, 2025-11-10; extended to Adam
  parameters in record #50) — Liang et al., arXiv:2411.16085.
- **Aligning batch starts with EoS** and capping document length
  (record #26, 2025-07-13).
- **Sampled softmax** over a shared candidate set for most of
  training (record #92; +8.40 s, the largest single ablation item).

## The current record's ablation (PR #360)

| Component | Estimated net seconds saved |
|---|---|
| Sampled-softmax training loss | +8.40 |
| Hashed n-gram embeddings | +7.05 |
| ANVIL optimizer stack | +5.08 |
| Full-stack FP8 | +4.96 |
| Mixed-width attention | +3.82 |
| Training-step graph capture | +2.99 |
| Sparse grad comms & data loader | +1.20 |
| MUDD residual mix | +0.48 |
| **Total** | **+33.98** |

The author converted loss improvements to time using an estimated
164 ms/millinat exchange rate (empirically 120–250 ms/millinat) and
notes most ablations were n=2. Treat these as estimates, not exact
measurements.

## Caveats

- Kernel and communication tricks are hardware- and software-version
  specific (pinned `torch==2.10` cu128, CUDA 13 runtime for the
  current record's attention kernel). Numbers do not transfer to
  other GPUs or drivers.
- The upstream README warns that some record gains come from
  techniques that impose structure unlikely to scale; systems
  optimizations, by contrast, tend to transfer — but only with
  re-engineering.
