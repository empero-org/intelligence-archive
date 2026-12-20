# YOCO evolutions and cross-layer KV sharing

*Original synthesis for the Intelligence Archive, 2026-12-20. This note covers direct successors of YOCO and closely related cache-compression methods. It is a literature and reproducibility map, not a benchmark or a claim that the methods are interchangeable. See `PROVENANCE.md` for exact versions, licenses, code pins, and verification limits.*

## Scope

YOCO's central idea is to produce a shared global KV cache in a self-decoder and reuse it in a cross-decoder. Later work changes different parts of that design:

- restore capacity with learned KV combinations;
- add recursion only to the efficient self-decoder;
- share sparse routing indices;
- bridge only selected full-attention layers;
- reconstruct caches from multiple source layers;
- reuse first-layer Value heads or SSM memory;
- approximate late-layer caches without training the backbone.

These methods differ in cache footprint, prefill/decode computation, I/O, approximation error, and training requirements. They should not be collapsed into one “KV compression” leaderboard.

## Direct evolutions

| Method | Mechanism | Reported result and qualification |
|---|---|---|
| **YOCO++** — [2604.13556v1](https://arxiv.org/abs/2604.13556v1) | Adds learnable weighted residual connections between each bottom-half layer's KVs and the bottom layer's KVs; the top half reuses the enhanced middle cache. | Reports 50% cache reduction and best average zero-shot accuracy `48.99` versus `48.37` for its Transformer baseline on a 1.1B TinyLlama-style setup. A scaling factor (`λ=35`) helps learning. Additional cache-I/O considerations remain in the full text. |
| **Universal YOCO (YOCO-U)** — [2604.01220v1](https://arxiv.org/abs/2604.01220v1) | Iterates a shared self-decoder `T` times while leaving the cross-decoder and global cache unchanged. | Global cache is independent of `T`; local cache scales with window and iterations. Reports `ΔL=0.033` at matched FLOPs in one comparison, an 80B versus 210B token comparison, and `+4.45` average end-task gain under its equal-FLOPs setup. Specific MoE/training configuration. |
| **CLSA** — [2606.06467v1](https://arxiv.org/abs/2606.06467v1) | A single-head query-aware indexer computes token-level top-`k` routing once and shares it across cross-decoder layers. Multi-layer distillation trains the indexer. | Reports up to `7.6x` decoding speedup and `17.1x` overall throughput improvement at 128K in its 4B setup. Its benchmark table includes some quality regressions, so speedup is not uniform quality improvement. |
| **HySparse2** — [2609.26368v1](https://arxiv.org/abs/2609.26368v1) | Outer full-attention-only KV bridging plus inner sparse K/V and index reuse; token-level selection and a forced recent window replace the separate SWA branch. | Reports better long-context retrieval and multi-turn agentic results than HySparse and Hybrid SWA while reducing prefill computation and KV storage in an 80B-A3B MoE setup. |
| **FusedKV / FusedKV-Lite** — [2512.03870v3](https://arxiv.org/abs/2512.03870v3) | Reconstructs caches using learnable fusion of bottom and middle layers; Lite directly reuses middle-layer keys and bottom-layer values. Includes post-RoPE fusion analysis. | Reports 50% cache-memory reduction with lower validation perplexity than the standard decoder in its experiments. Full text reports I/O costs: FusedKV attention throughput was 28.4% lower in one kernel comparison and memory-bound TPOT increased about `1.5x`; Lite reduces that overhead at a slight perplexity cost. |
| **SkipV1Former** — [2510.16807v2](https://arxiv.org/abs/2510.16807v2) | Reuses half of the first layer's Value heads in deeper layers while computing the other half normally. | About 25% total KV-cache reduction; combinations with GQA/MLA and YOCO-style key sharing reach about 50% in reported variants. Uptraining uses `10–15%` additional compute. The mesa-optimization argument is a simplified motivation, not a general proof. |
| **SambaY** — [2507.06607v3](https://arxiv.org/abs/2507.06607v3) | Uses a Samba/SSM self-decoder and Gated Memory Units in place of half the cross-attention layers, sharing previous SSM readout states. | Linear prefill and reduced memory I/O for replaced layers. Reports fitted irreducible loss `C=0.58` in its FLOPs-scaling comparison and up to `10x` decoding throughput for its largest Phi4-mini-Flash-Reasoning configuration on a 2K prompt / 32K generation vLLM setup. |
| **RidgeFill** — [2611.09709v1](https://arxiv.org/abs/2611.09709v1) | Fits closed-form ridge maps from a split state to each late layer's input; uses an exact tail and selected exact rows. No backbone training and no token dropping. | Related to, but not identical to, YOCO. Reports deployment-specific prefill speedups of `1.25–1.31x` and `1.50–1.60x`, with retrieval/loss changes and intervals that sometimes include zero. Average token loss can hide filled-region errors. |

## Related but distinct methods

- **CLA (Cross-Layer Attention):** Brandon et al., [2405.12981v1](https://arxiv.org/abs/2405.12981v1). Shares K/V heads between adjacent layers, reporting another `2x` cache reduction relative to MQA while maintaining nearly the same accuracy in 1B/3B experiments. It uses interleaved storage/reconstruction layers rather than YOCO's contiguous self/cross-decoder split.
- **SwiftKV:** Qiao et al., [2410.03960v3](https://arxiv.org/abs/2410.03960v3). Prefills later-layer caches from an earlier layer's output and applies knowledge-preserving distillation. Reports `25–50%` prefill-FLOP reduction, up to `2x` aggregate throughput, and `60%` lower time per output token in its serving evaluations. It is a trained cache-fill/distillation method, not the original YOCO architecture.
- **GQA/MLA:** within-layer KV-head sharing and low-rank compression are complementary axes, not cross-layer cache sharing.
- **DeepSeek-V4.1-Flash:** RidgeFill names this system as another trained cache-projection design. No primary technical report or official architecture source was verified in this pass, so it is only an unverified related lead here.

## Implementation and reproducibility map

Commits are inspected pins, not claims of current maintenance. No upstream code is vendored. License metadata should be checked against the actual license file before reuse.

| Project | Repository and commit | License / qualification |
|---|---|---|
| Original YOCO | [microsoft/unilm](https://github.com/microsoft/unilm/tree/master/YOCO), path commit `f4f7b27aa08932ade248ab7a33aba7d444d3319e` | Full MIT license text checked. |
| YOCO++ | [wuyou2002/YOCO-plus](https://github.com/wuyou2002/YOCO-plus), `5f284c86d7a1ae47a47c2ea6b3a1ac4a305ad9a3` | No LICENSE file at the pin; README says it is built on LCKV. Upstream license unresolved. |
| FusedKV | [LivingFutureLab/FusedKV](https://github.com/LivingFutureLab/FusedKV), `8205410c61ed38107bf3147dc1960cd37d9b8fbf` | README has an MIT badge, but no LICENSE file at the pin and metadata is null; treat as unresolved. |
| SkipV1Former | [Zhoutong-Wu/SkipV1Former](https://github.com/Zhoutong-Wu/SkipV1Former), `72fedeaa5540a1774a734d27fc6ec149698b54c5` | Full Apache-2.0 license text checked despite `NOASSERTION` metadata. |
| SambaY / ArchScale | [microsoft/ArchScale](https://github.com/microsoft/ArchScale), `c2ec1d6903d248842cd1568cc76577e77c96feaa` | Full MIT license text checked. |
| SwiftKV | [snowflakedb/arctictraining](https://github.com/snowflakedb/arctictraining), `ac49f99379b1b557a7fd2cf86f92653ce9be9f9a` | Apache-2.0 metadata; linked by SwiftKV. |
| RidgeFill serving fork | [Approximate-Science/llama.cpp-ridgefill](https://github.com/Approximate-Science/llama.cpp-ridgefill), `2bdbd045f63a9cb8b2b15ce7e49e3e8a7d479fd9` | Full MIT license text checked (`Copyright (c) 2023-2026 The ggml authors`). |
| RidgeFill data/code | [Approximate-Science/ridgefill-data](https://github.com/Approximate-Science/ridgefill-data), `38f01e93b651b17917bbd32fe699410c2306970f` | Full Apache-2.0 license text checked. |

No official repository was verified for CLSA, HySparse2, or Universal YOCO in the checked paper HTML and GitHub searches. This is a search-qualified negative result, not proof that no code exists.

## Evaluation priorities

1. Separate cache storage, cache computation, routing, and reconstruction costs.
2. Evaluate quality in the region affected by an approximation: filled-region retrieval, long-range dependency loss, and exact-versus-approximate generation.
3. Account for additional projection/fusion I/O and recurrent-state updates, not just cache bytes.
4. Match model size, training tokens/FLOPs, context length, KV heads, batch size, hardware, and evaluation protocol before comparing methods.
5. Pin paper versions and code commits; distinguish official implementations from third-party reproductions and inspect actual licenses.

## Evidence limits

No training runs, checkpoint evaluations, or serving benchmarks were repeated for this archive note. Numerical claims are authors' reports from the pinned preprints. Implementation links are provided for reproducibility, not as endorsements or relicensing of upstream code.
