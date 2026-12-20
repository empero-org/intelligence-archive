# Provenance — `fp8-serving-vs-quantization`

Verified against primary, openly available sources on **2026-12-20**.
Original synthesis; no upstream code copied.

| Claim area | Primary source | Pinned reference |
|---|---|---|
| Native FP8 training (128×128 weights, 1×128 activations, FP32 accumulation, <0.25% loss error), FP8-only weights | DeepSeek-V3 Technical Report, arXiv:2412.19437 §3.3 | <https://arxiv.org/abs/2412.19437> |
| Kimi K2 FP8 storage-only (not in computation) | Kimi K2 report, arXiv:2507.20534 §2.4.3 | <https://arxiv.org/abs/2507.20534> |
| Qwen3-235B BF16 base + post-hoc FP8 checkpoint; W8A8 / FP8-Marlin guidance | Qwen3 report, arXiv:2505.09388; HF `config.json` files; Qwen deployment docs | <https://arxiv.org/abs/2505.09388> |
| Kimi K3 MXFP4 weights / MXFP8 activations, QAT | HF model card `moonshotai/Kimi-K3` | <https://huggingface.co/moonshotai/Kimi-K3> |
| FP8 KV cache (vLLM / SGLang) | vLLM quantized-KV-cache docs; SGLang docs | <https://docs.vllm.ai/> |
| TensorRT-LLM INT4/8 for V3; NVFP4 cold-page compression | DeepSeek-V3 README §6; TensorRT-LLM KV-cache-compression blog | <https://github.com/deepseek-ai/DeepSeek-V3> |

## Verification notes

- Kimi K2 FP8 conversion procedure: not documented in fetched
  sources.
- DeepGEMM TFLOPS claim: README news only.
