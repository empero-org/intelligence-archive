# Provenance — `frontier-serving-economics`

Verified against primary, openly available sources on **2026-12-20**.
Original synthesis; no upstream code copied. Prices as fetched
2026-12-20. `[calculation]` = derived arithmetic; `[marketing]` =
vendor/projected, not independently verified.

| Claim area | Primary source | Pinned reference |
|---|---|---|
| PagedAttention utilisation 96.3%, 2–4× | Kwon et al., arXiv:2309.06180 | <https://arxiv.org/abs/2309.06180> |
| DistServe 7.4× / 12.6× SLOs | Zhong et al., arXiv:2401.09670 | <https://arxiv.org/abs/2401.09670> |
| Splitwise 1.4× / 20% lower cost | Patel et al., arXiv:2311.18677 | <https://arxiv.org/abs/2311.18677> |
| Mooncake +75% production / 525% simulated | Qin et al., arXiv:2407.00079 | <https://arxiv.org/abs/2407.00079> |
| DeepSeek-V3: MLA, EP32, TP4, 2.788M H800-hours (training) | arXiv:2412.19437 | <https://arxiv.org/abs/2412.19437> |
| DeepSeek-V2: 93.3% KV reduction, 5.76× | arXiv:2405.04434 | <https://arxiv.org/abs/2405.04434> |
| Sarathi chunked prefill (28.3× blow-up, 10× decode) | arXiv:2403.02310; SARATHI arXiv:2308.16369 | arXiv (open access) |
| FlexGen weight offload (1 tok/s) | arXiv:2303.06865 | <https://arxiv.org/abs/2303.06865> |
| SGLang RadixAttention 6.4× | arXiv:2312.07104 | <https://arxiv.org/abs/2312.07104> |
| GPTQ / SmoothQuant / AWQ | arXiv:2210.17323; arXiv:2211.10438; arXiv:2306.00978 | arXiv (open access) |
| LMCache | arXiv:2510.09665 | <https://arxiv.org/abs/2510.09665> |
| H100 / GB200 / NVLink / Quantum-X800 specs | NVIDIA product pages | <https://www.nvidia.com/> |
| DeepSeek / Anthropic API pricing | DeepSeek API pricing page; Anthropic pricing | fetched 2026-12-20 |

## Verification notes

- Unverified: RoCE bandwidth, AMD MI300X specs, any verified
  2T serving tokens/sec at production SLOs.
- Marketing-only: NVIDIA 30×/25×/50× claims, FP4 quality.
