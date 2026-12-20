# FP8 Serving vs. Major Quantization — Keeping the Compute Path

*Archive note: original synthesis for the Intelligence Archive,
2026-12-20. No upstream code is vendored; see `PROVENANCE.md`.*

"Quantization" covers three different things in frontier serving,
with very different accuracy/cost trade-offs. This folder
separates them, because conflating them is the most common error
in serving discussions.

## 1. FP8 compute (the frontier default)

FP8 E4M3 is a *floating-point compute format* for weights **and**
activations, with fine-grained per-block scales, running on
hardware tensor-core paths:

- **DeepSeek-V3** trained natively in FP8: weights in 128×128
  blocks, activations in 1×128 tiles, FP32 accumulation promoted
  to CUDA cores every 128 MMA elements; FP8-vs-BF16 relative
  loss error < 0.25% on smaller-model validation. Only FP8
  weights are shipped.
- **Kimi K2** shipped "block-fp8" checkpoints but did *not*
  apply FP8 in computation — FP8 E4M3 (1×128, FP32 scales) was
  used only for storing insensitive activations.
- **Qwen3-235B-A22B** ships BF16; a separate post-hoc block-FP8
  checkpoint exists (E4M3, dynamic, 128×128, norms/gates/lm_head
  excluded). Qwen's deployment docs: FP8 models are block-wise,
  W8A8 on CC > 8.9, FP8-Marlin W8A16 fallback on Ampere.
- **Kimi K3** uses MXFP4 weights / MXFP8 activations with
  quantization-aware training (per its model card) — a
  training-aware variant, not post-hoc compression.

FP8 halves weight memory vs. BF16 (2.4T: 4.8 TB → 2.4 TB) while
keeping a full floating-point compute path. That is the sense
in which frontier serving is "efficient without major quants".

## 2. Major (weight-only) quantization — the thing being avoided

INT4/INT8 weight-only schemes (GPTQ, AWQ, NVFP4, TensorRT-LLM
INT4/8) shrink *stored* weights without an equivalent compute
path, trading accuracy for memory. They dominate consumer
local inference (llama.cpp GGUF, MLX) and are legitimate there,
but frontier serving of 2T-class models uses FP8 compute
instead, because the models already fit (with sharding) and
accuracy at this scale is the product. Qwen's GPTQ/AWQ docs
are Qwen2.5-era examples; the GPTQ page is marked "to be
updated for Qwen3".

## 3. FP8 KV cache — a separate, minor step

Halving KV-cache bytes (8-bit K/V vs. 16-bit BF16, before scale
overhead) lets more tokens and requests fit, raising throughput
and context length. vLLM (`kv_cache_dtype="fp8"`, per-tensor or
per-head scales), SGLang (FP8 E4M3/E5M2, "minimal accuracy
degradation" per docs). Dequantization must be fused into the
attention kernel. TensorRT-LLM's NVFP4 cold-page compression
(0.5625 B/value, CPU/disk tiers) is a more aggressive, separate
scheme for inactive KV.

## Decision guidance

- **Weights**: FP8 E4M3 blockwise (128×128) for frontier
  serving; BF16 only when hardware lacks FP8 tensor cores.
- **Activations**: FP8 where the stack supports it (DeepSeek's
  native training proves the format; others convert).
- **KV cache**: FP8 for active pages; paging/eviction for the
  rest; NVFP4 only for cold tiers.
- **INT4/INT8 weight-only**: local/edge inference, or when the
  model cannot fit otherwise — accept the accuracy trade-off
  explicitly, and measure it.

## Caveats

- Kimi K2's FP8 weight-conversion procedure was not documented
  in fetched sources.
- DeepGEMM's "1550 TFLOPS on H800" is a README news claim; the
  underlying PRs were not fetched.
- Accuracy numbers above are the papers'/docs' reported
  results, not re-measured.
