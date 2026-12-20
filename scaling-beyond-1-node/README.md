# Scaling Beyond One Node — Serving 2T-Class Models

*Archive note: original synthesis for the Intelligence Archive,
2026-12-20. No upstream code is vendored; see `PROVENANCE.md`.
Qwen3.8 (2.4T/95B) and Kimi K3 (2.8T/104B) are scale examples
only; this folder is about the general problem.*

## The capacity wall

Serving a 2T-class MoE starts with arithmetic, not optimization:

| Model | Weights in BF16 | Weights in FP8 | 80 GB GPUs just for weights |
|---|---|---|---|
| Qwen3.8-2.4T-A95B | ~4.8 TB | ~2.4 TB | 60 (BF16) / 30 (FP8) |
| Kimi K3 (2.8T) | ~5.6 TB | ~2.8 TB | 70 (BF16) / 35 (FP8) |

Before any KV cache, activations, or redundant experts. A single
8-GPU node (640 GB HBM) cannot hold even the FP8 weights of
either model. Multi-node serving is mandatory, and the design
question is *which* parallelism axis carries the scale.

## The parallelism axes

- **Tensor parallelism (TP)**: splits each matrix across GPUs;
  every layer needs an all-reduce. Fine within a node (NVLink);
  communication overhead grows across nodes. DeepSeek-V3's
  inference design keeps TP at 4 ("limits the overhead of TP
  communication").
- **Expert parallelism (EP)**: shards experts across GPUs; tokens
  dispatch via all-to-all. This is the axis that scales for MoE
  (V3 prefill EP32, decode EP320 — one expert per GPU).
- **Data parallelism (DP)**: independent request streams per
  replica group; V3 decode uses DP80 over 320 GPUs. Kimi K2's
  guide: pure TP only up to 16 GPUs, then DP+EP.
- **Pipeline parallelism (PP)**: splits layers across GPUs.
  Dominant in *training* (V3: PP16 + EP64, no TP; Kimi K2:
  PP16 + EP16, rejecting DualPipe because it doubles
  parameter/gradient memory). Not used for inference in the
  verified designs.

## The interconnect hierarchy

- **NVLink/NVSwitch (intra-node)**: ~160 GB/s per link in the
  V3 paper's accounting, ≈3.2× InfiniBand's ~50 GB/s. TP and
  local expert dispatch live here.
- **InfiniBand / RoCE (inter-node)**: V3 used IB; Kimi K2 used
  8×400 Gbps RoCE. Cross-node all-to-all is the cost center:
  node-limited routing caps a token at ≤4 nodes, and dispatch
  goes IB-first to the same-index GPU, then NVLink forwarding.
  Moonshot's blog recommends "supernode configurations with 64
  or more accelerators" for Kimi K3 — i.e., treat the NVLink
  domain as the unit and scale nodes around it.

## Prefill and decode want different shapes

Prefill is compute-bound (processes the whole prompt at once);
decode is memory-bound (one token at a time, reading weights).
DeepSeek-V3 §3.4 sizes them differently: prefill minimum unit
4 nodes / 32 GPUs (attention TP4 + sequence parallelism + DP8,
MoE EP32, two micro-batches overlapped); decode minimum unit
40 nodes / 320 GPUs (attention TP4 + DP80, MoE EP320, batch per
expert usually ≤256 tokens, "the bottleneck is memory access
rather than computation"). Kimi K2's SGLang example mirrors
this: 4 prefill nodes (TP32/DP32) + 12 decode nodes
(TP96/DP96, low-latency DeepEP mode). See `inference-systems`
for disaggregation in general.

## What actually limits throughput at this scale

1. **Weight memory capacity** — the 2T arithmetic above.
2. **All-to-all dispatch/combine** on the decode critical path
   (hence DeepEP's low-latency mode, FP8 dispatch, redundant
   experts for load balance).
3. **KV cache at 256K–1M context** — mitigated by MLA-style
   latent KV and linear-attention layers (see
   `moe-inference-at-scale`), paging, and FP8 KV.
4. **Prefill/decode interference** — mitigated by chunked
   prefill and disaggregation.

## Caveats

- No 2T-class production serving numbers (tokens/s, TTFT/TPOT)
  were found in primary sources; the parallelism reasoning is
  extrapolated from ≤ 1.04T systems (Kimi K2, DeepSeek-V3).
- The V3 paper's interconnect figures (160 vs 50 GB/s) are
  per-link numbers from 2024-era hardware; treat as ratios,
  not current specs.
