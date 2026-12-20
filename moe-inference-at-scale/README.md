# MoE Inference at Scale — Expert Parallelism, MLA, and FP8 Compute

*Archive note: original synthesis for the Intelligence Archive,
2026-12-20. No upstream code is vendored; see `PROVENANCE.md`.
Qwen3.8 (2.4T/95B) and Kimi K3 (2.8T/104B) are used only as scale
examples; the techniques below are general.*

## Why MoE changes serving

A 2T-class MoE activates only ~4% of its parameters per token
(Qwen3.8: 95B of 2.4T; Kimi K3: 104B of 2.8T). Decode FLOPs are
therefore modest, but **all** weights must still reside in HBM,
and every token requires dispatching its hidden state to 10–16
different experts, possibly on different GPUs. The serving
problems become: (1) sharding experts, (2) all-to-all dispatch
cost, (3) KV-cache size at 256K–1M context.

## Expert parallelism and all-to-all

- **Expert parallelism (EP)** shards experts across GPUs; tokens
  are dispatched to their routed experts (all-to-all) and results
  combined. DeepSeek-V3's inference design (§3.4 of
  arXiv:2412.19437): prefill minimum unit 4 nodes / 32 GPUs
  (attention TP4 + sequence parallelism + DP8; MoE EP32, with
  32 redundant experts re-balanced every ~10 min); decode
  minimum unit 40 nodes / 320 GPUs (attention TP4 + DP80; MoE
  EP320, one expert per GPU). The paper keeps TP small (4) —
  "its small TP size of 4 limits the overhead of TP
  communication" — and pushes scale onto EP/DP. Pipeline
  parallelism is a *training* axis in the paper, not an inference
  one.
- **Bandwidth asymmetry**: NVLink ≈ 160 GB/s vs. InfiniBand
  ≈ 50 GB/s (3.2×) — hence node-limited routing (≤ 4 nodes per
  token), first sending over IB to the same-index GPU then
  forwarding over NVLink, and dispatch+combine dominating the
  decode critical path (low-latency direct IB + IBGDA). Only 20
  of 132 SMs were needed to saturate IB+NVLink in the V3 design.
- **DeepEP** (deepseek-ai/DeepEP) is the open-source descendant:
  high-throughput and low-latency EP all-to-all kernels,
  including FP8 dispatch and NVLink exchange for redundant
  experts; current version unifies both modes in one `EPBuffer`
  with DeepJIT + NCCL Gin. Do not backdate its current API to
  the V3 paper — the paper describes its own kernels.
- **DeepGEMM** (deepseek-ai/DeepGEMM): FP8/FP4/BF16 GEMM
  library; M-axis grouped GEMMs for experts (contiguous layout
  for training/prefill, masked layout for CUDA-graph decode).

## MLA: compressing the KV cache

Multi-head Latent Attention (DeepSeek-V3 §2.1.1) jointly
compresses K and V into a low-rank latent `c^KV` (dim 512) plus a
decoupled RoPE key (dim 64) — only those need caching during
generation, vs. 2 × 128 × 128 = 32,768 dims for standard MHA
(~57× fewer cached elements, derived from the paper's
hyperparameters; the paper claims only "significantly reduced
KV cache"). Kimi K3 uses the same idea (`kv_lora_rank: 512`,
24 Gated-MLA layers among 93). Combined with linear-attention
layers (Gated DeltaNet / KDA) that keep constant-size recurrent
state instead of a KV cache, this is what makes 256K–1M context
feasible at frontier scale.

## FP8 compute vs. major quantization

FP8 in frontier serving is a **floating-point compute format**
(E4M3, fine-grained per-block scales, hardware tensor-core path)
used for weights *and* activations:

- **DeepSeek-V3** trained natively in FP8: weights in 128×128
  blocks, activations in 1×128 tiles, FP32 accumulation promoted
  to CUDA cores every 128 MMA elements; FP8-vs-BF16 relative
  loss error < 0.25% on smaller-model validation (§3.3). Only
  FP8 weights are shipped.
- **Kimi K2** shipped "block-fp8" checkpoints but did *not*
  apply FP8 in computation (FP8 only for storing insensitive
  activations, per its paper §2.4.3).
- **Qwen3-235B-A22B** ships BF16; a separate post-hoc block-FP8
  checkpoint exists (E4M3, dynamic, 128×128, norms/gates/lm_head
  excluded).

**Major quantization** (INT4/INT8 weight-only, GPTQ/AWQ, NVFP4)
is a different family: it shrinks *stored* weights without a
compute path of the same fidelity, and is what this archive's
serving guidance deliberately avoids. FP8 KV cache is a third,
separate use (see `inference-systems`). Conflating these three
is the main error to avoid.

## Redundant experts and load balance

V3 prefill carries 32 redundant experts (8 original + 1 redundant
per GPU, re-balanced ~every 10 min); decode puts one expert per
GPU with 64 GPUs hosting redundant/shared experts. Kimi K2's
guide uses `--ep-num-redundant-experts 96` on decode nodes.
Redundancy buys load balance when routing is skewed — at the
cost of duplicate weight memory.

## Caveats

- The V3 paper gives no inference throughput/latency numbers.
- DeepEP/DeepGEMM READMEs have evolved past the V3 era; current
  APIs are not backdated here.
- MTP speculative-decoding acceptance/speedup numbers were not
  verified for any model.
- All parallelism reasoning is extrapolated from ≤ 1.04T systems
  (Kimi K2); no 2T-class production serving numbers were found
  in primary sources.
