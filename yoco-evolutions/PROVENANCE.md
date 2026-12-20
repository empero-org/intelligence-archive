# Provenance — `yoco-evolutions`

Original archive synthesis prepared on **2026-12-20**. No upstream source code, datasets, weights, checkpoints, figures, or model artifacts are vendored. No new training, checkpoint evaluation, or serving benchmark was performed for this contribution.

## Primary sources and exact pins

| Method / claim area | Primary source | Exact version / license / verification |
|---|---|---|
| YOCO++ weighted KV residual connections and efficiency/quality results | You Wu et al., *YOCO++: Enhancing YOCO with KV Residual Connections for Efficient LLM Inference* | [arXiv:2604.13556v1](https://arxiv.org/abs/2604.13556v1), v1 dated 2026-04-15. Abstract page displays **CC BY 4.0**. Abstract and HTML method/efficiency/results sections were checked. |
| Universal YOCO recursion and depth scaling | Yutao Sun et al., *Universal YOCO for Efficient Depth Scaling* | [arXiv:2604.01220v1](https://arxiv.org/abs/2604.01220v1), v1 dated 2026-04-01. Abstract page displays **arXiv non-exclusive distribution**. Abstract and HTML architecture/training/results sections were checked. |
| CLSA shared routing and multi-layer distillation | Yutao Sun et al., *You Only Index Once: Cross-Layer Sparse Attention with Shared Routing* | [arXiv:2606.06467v1](https://arxiv.org/abs/2606.06467v1), v1 dated 2026-06-04. Abstract page displays **arXiv non-exclusive distribution**. Abstract and HTML method/results sections were checked. |
| HySparse2 two-level KV sharing and prefill early exit | Jianyu Wei et al., *HySparse2: Hybrid Sparse Attention with Two-Level KV Sharing* | [arXiv:2609.26368v1](https://arxiv.org/abs/2609.26368v1), v1 dated 2026-09-22. Abstract page displays **arXiv non-exclusive distribution**. Abstract and HTML architecture/evaluation sections were checked. |
| FusedKV / FusedKV-Lite reconstruction, RoPE analysis, and I/O results | Hongzhan Lin et al., *Reconstructing KV Caches with Cross-layer Fusion for Enhanced Transformers* | [arXiv:2512.03870v3](https://arxiv.org/abs/2512.03870v3), v3 dated 2026-02-19. No CC/reuse license was identified on the checked abstract page. Abstract and HTML method/results sections were checked. |
| SkipV1Former first-layer Value-head reuse and uptraining | Zhoutong Wu et al., *Improving Model Representation and Reducing KV Cache via Skip Connections with First Value Heads* | [arXiv:2510.16807v2](https://arxiv.org/abs/2510.16807v2), v2 dated 2025-10-23. Abstract page displays **arXiv non-exclusive distribution**. Abstract and HTML architecture/extension/results sections were checked. |
| SambaY decoder-hybrid-decoder and GMU memory sharing | Liliang Ren et al., *Decoder-Hybrid-Decoder Architecture for Efficient Reasoning with Long Generation* | [arXiv:2507.06607v3](https://arxiv.org/abs/2507.06607v3), v3 dated 2025-10-25. Abstract page displays **CC BY 4.0**. Abstract and HTML architecture/scaling/serving sections were checked. |
| RidgeFill training-free late-layer cache filling | Dylan Johnston and Robert P. Smith, *RidgeFill: Training-Free Late-Layer Cache Fill for Faster Prefill* | [arXiv:2611.09709v1](https://arxiv.org/abs/2611.09709v1), v1 dated 2026-11-06. Abstract page displays **CC BY 4.0**. Abstract and HTML method/evaluation sections were checked. |
| CLA adjacent-layer K/V sharing | William Brandon et al., *Reducing Transformer Key-Value Cache Size with Cross-Layer Attention* | [arXiv:2405.12981v1](https://arxiv.org/abs/2405.12981v1), v1 dated 2024-05-21. Abstract page displays **CC BY 4.0**. |
| SwiftKV prefill transformation and distillation | Aurick Qiao et al., *SwiftKV: Fast Prefill-Optimized Inference with Knowledge-Preserving Model Transformation* | [arXiv:2410.03960v3](https://arxiv.org/abs/2410.03960v3), v3 dated 2025-06-02. Abstract page displays **CC BY 4.0**. Abstract and HTML method/results sections were checked. |
| Original YOCO architecture used for comparison | Yutao Sun et al., *You Only Cache Once: Decoder-Decoder Architectures for Language Models* | [arXiv:2405.05254v2](https://arxiv.org/abs/2405.05254v2), v2 dated 2024-05-09. Abstract page displays **arXiv non-exclusive distribution**. |

## Implementation references and license status

| Repository | Commit pin | License / verification note |
|---|---|---|
| [microsoft/unilm](https://github.com/microsoft/unilm), `YOCO/` | `f4f7b27aa08932ade248ab7a33aba7d444d3319e` | Full **MIT** license text checked, `Copyright (c) Microsoft Corporation`. Path-specific pin inspected; repository HEAD was `51efcc539594757abf9801102c834a63406b5084`. |
| [wuyou2002/YOCO-plus](https://github.com/wuyou2002/YOCO-plus) | `5f284c86d7a1ae47a47c2ea6b3a1ac4a305ad9a3` | No LICENSE file at the pinned commit (raw request returned 404). README says it is built on LCKV; upstream LCKV license was not established. |
| [LivingFutureLab/FusedKV](https://github.com/LivingFutureLab/FusedKV) | `8205410c61ed38107bf3147dc1960cd37d9b8fbf` | README displays an MIT badge, but no LICENSE file at the pin and GitHub metadata is null. Treat license as unresolved. |
| [Zhoutong-Wu/SkipV1Former](https://github.com/Zhoutong-Wu/SkipV1Former) | `72fedeaa5540a1774a734d27fc6ec149698b54c5` | Full **Apache-2.0** license text checked despite GitHub `NOASSERTION` metadata. |
| [microsoft/ArchScale](https://github.com/microsoft/ArchScale) | `c2ec1d6903d248842cd1568cc76577e77c96feaa` | Full **MIT** license text checked, `Copyright (c) Microsoft Corporation`. |
| [snowflakedb/arctictraining](https://github.com/snowflakedb/arctictraining) | `ac49f99379b1b557a7fd2cf86f92653ce9be9f9a` | **Apache-2.0** metadata; linked by SwiftKV. |
| [Approximate-Science/llama.cpp-ridgefill](https://github.com/Approximate-Science/llama.cpp-ridgefill) | `2bdbd045f63a9cb8b2b15ce7e49e3e8a7d479fd9` | Full **MIT** license text checked, `Copyright (c) 2023-2026 The ggml authors`. |
| [Approximate-Science/ridgefill-data](https://github.com/Approximate-Science/ridgefill-data) | `38f01e93b651b17917bbd32fe699410c2306970f` | Full **Apache-2.0** license text checked. |

No repository code is copied into this PR. Commit pins identify inspected revisions, not current maintenance status or executed benchmarks. No official repository was verified for CLSA, HySparse2, or Universal YOCO in the checked paper HTML and GitHub searches; this is a search-qualified negative result.

## Verification and interpretation notes

- YOCO++'s reported efficiency comparison includes additional cache-I/O discussion in the full text. The README does not claim zero overhead in every deployment.
- Universal YOCO's global cache is independent of recursion count, but local efficient-attention state scales with iterations and window size. Its numerical results are specific to the reported MoE/training setup.
- CLSA's speedup claims coexist with some benchmark regressions in its own table; the README does not claim uniform quality improvement.
- FusedKV's RoPE compatibility depends on its stated symmetric-weight condition. Its full text reports non-negligible I/O costs for fusion; FusedKV-Lite trades a slight perplexity increase for lower I/O.
- SkipV1Former's theoretical mesa-optimization discussion is presented as motivation, not as a general proof of superiority.
- SambaY's fitted irreducible-loss result and throughput claims are setup-specific; its scaling analysis also reports shared compute-efficiency exponents under μP++.
- RidgeFill is a related cache-fill method, not a drop-in YOCO replacement. Its paper reports quality changes and intervals that sometimes include zero; average token loss can hide filled-region errors.
- DeepSeek-V4.1-Flash is named by RidgeFill, but no primary technical report or official architecture source was verified in this pass. It is not presented as an established lineage step.
- ArXiv abstract/HTML pages and GitHub metadata/license files were checked on 2026-12-20. ArXiv open access is not treated as a reuse license, and GitHub metadata is not a substitute for reading the actual license file.

## Contribution rights and reuse

- **Maintainer authorization (2026-12-20):** the authenticated contributor requested this submission in the current session for the archive's MITNC-1.0 license. This records that contribution request; it does not assert authorization from any third party.
- **Scope:** this archive contributes original prose and links only. No upstream code, datasets, weights, checkpoints, figures, or model artifacts are vendored.
- **Upstream rights:** linked papers and repositories remain under their original licenses and are not relicensed by MITNC-1.0.
- **Attribution:** preserve source links, version/commit pins, and license notices in this file and in the linked upstream materials.
