# Provenance — `scaling-beyond-1-node`

Verified against primary, openly available sources on **2026-12-20**.
Original synthesis; no upstream code copied. Qwen3.8 and Kimi K3
appear only as scale examples.

| Claim area | Primary source | Pinned reference |
|---|---|---|
| TP4 / EP32 / EP320 / DP80 inference units; NVLink 160 vs IB 50 GB/s; node-limited routing; PP16+EP64 training, no TP | DeepSeek-V3 Technical Report, arXiv:2412.19437 | <https://arxiv.org/abs/2412.19437> |
| Kimi K2: PP16 + EP16, RoCE, DualPipe rejection; 16-GPU min; SGLang 4 prefill + 12 decode nodes | arXiv:2507.20534; MoonshotAI/Kimi-K2 `docs/deploy_guidance.md` | <https://github.com/MoonshotAI/Kimi-K2> |
| "64 or more accelerators" supernode recommendation | Moonshot Kimi K3 blog | <https://www.kimi.com/blog/kimi-k3> |
| Scale examples (2.4T/95B; 2.8T/104B) | HF model cards `Qwen/Qwen3.8-2.4T-A95B`, `moonshotai/Kimi-K3` | Hugging Face (fetched 2026-12-20) |

## Verification notes

- Weight-memory arithmetic (BF16 = 2 B/param, FP8 = 1 B/param)
  is derived, not quoted.
- Interconnect figures are the V3 paper's 2024-era per-link
  numbers; used as ratios only.
- No 2T-class production serving numbers found in primary
  sources; parallelism reasoning extrapolated from ≤ 1.04T.
