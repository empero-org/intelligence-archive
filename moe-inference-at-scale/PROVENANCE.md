# Provenance — `moe-inference-at-scale`

Verified against primary, openly available sources on **2026-12-20**.
Original synthesis; no upstream code copied.

| Claim area | Primary source | Pinned reference |
|---|---|---|
| MLA (latent `c^KV` 512 + RoPE key 64), MTP, §3.4 prefill/decode units (32 / 320 GPUs), TP4, NVLink 160 vs IB 50 GB/s, node-limited routing, FP8 training details | DeepSeek-V3 Technical Report, arXiv:2412.19437 | <https://arxiv.org/abs/2412.19437> |
| DeepEP (EPBuffer, FP8 dispatch, DeepJIT + NCCL Gin) | deepseek-ai/DeepEP README | <https://github.com/deepseek-ai/DeepEP> |
| DeepGEMM (FP8/FP4/BF16 grouped GEMMs, masked decode layout) | deepseek-ai/DeepGEMM README | <https://github.com/deepseek-ai/DeepGEMM> |
| Kimi K2 training parallelism (PP16 + EP16, RoCE), FP8 storage-only | Kimi K2 report, arXiv:2507.20534 | <https://arxiv.org/abs/2507.20534> |
| Kimi K2 deployment (16-GPU min; SGLang PD example) | MoonshotAI/Kimi-K2 `docs/deploy_guidance.md` | <https://github.com/MoonshotAI/Kimi-K2> |
| Qwen3-235B: GQA not MLA; BF16 base + separate FP8 checkpoint | Qwen3 report, arXiv:2505.09388; HF `config.json` files | <https://arxiv.org/abs/2505.09388> |
| Qwen3.8 / Kimi K3 scale examples (2.4T/95B; 2.8T/104B; MLA `kv_lora_rank` 512) | HF model cards + `config.json` | <https://huggingface.co/Qwen/Qwen3.8-2.4T-A95B>, <https://huggingface.co/moonshotai/Kimi-K3> |

## Verification notes

- The ~57× MLA KV-cache reduction is derived from the paper's
  hyperparameters, not stated in the paper.
- DeepEP/DeepGEMM READMEs are live and have evolved past the
  V3 era; current APIs are not backdated.
- Unverified: MTP acceptance/speedup; DeepGEMM 1550 TFLOPS
  (README news only); 2T-class production serving numbers.
