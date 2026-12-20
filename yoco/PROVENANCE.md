# Provenance — `yoco`

Original archive synthesis prepared on **2026-12-20**. No upstream source code, datasets, weights, checkpoints, figures, or model artifacts are vendored. Experimental results are attributed to the original paper; no new training or serving benchmark was performed for this contribution.

## Primary source and code pin

| Claim area | Source | Exact version / license / verification |
|---|---|---|
| Decoder–decoder architecture, self-decoder/cross-decoder equations, cache and prefill complexity, training/scaling/long-context and inference results | Yutao Sun et al., *You Only Cache Once: Decoder-Decoder Architectures for Language Models* | [arXiv:2405.05254v2](https://arxiv.org/abs/2405.05254v2), v2 dated 2024-05-09. The abstract page displays **arXiv non-exclusive distribution**. Abstract and HTML sections 2–4 were checked. |
| Original implementation | [microsoft/unilm](https://github.com/microsoft/unilm), `YOCO/` directory | YOCO path commit [`f4f7b27aa08932ade248ab7a33aba7d444d3319e`](https://github.com/microsoft/unilm/tree/f4f7b27aa08932ade248ab7a33aba7d444d3319e/YOCO), dated 2024-08-26. The pinned `LICENSE` is **MIT**, `Copyright (c) Microsoft Corporation`; the full text was fetched and checked. Repository HEAD at inspection was `51efcc539594757abf9801102c834a63406b5084`, but the path-specific pin is used for reproducibility. |

## Verification and interpretation notes

- “Cache once” refers to the shared **global** KV cache. The self-decoder still has bounded local/window or recurrent state; the README explicitly avoids the misleading claim that the whole model has only one cache tensor.
- The original paper's early-exit statement is treated as an architectural property of its decoder–decoder computation. It is not generalized to approximate cache-fill methods, which can change quality.
- The 1M-context, memory, latency, and throughput figures are authors' reports for their model, kernels, hardware, and baseline setup. Multi-needle results are retained to avoid turning single-needle success into a universal long-context claim.
- The original `aka.ms/YOCO` link was followed to `microsoft/unilm/tree/master/YOCO`; the path-specific commit above was inspected rather than relying on an unversioned branch.
- Related methods named in the README are used only to define the research boundary. Their claims and licenses are not asserted by this original-architecture note.

## Contribution rights and reuse

- **Maintainer authorization (2026-12-20):** the authenticated contributor requested this submission in the current session for the archive's MITNC-1.0 license. This records that contribution request; it does not assert authorization from any third party.
- **Scope:** this archive contributes original prose and links only. No upstream code, datasets, weights, checkpoints, figures, or model artifacts are vendored.
- **Upstream rights:** the paper and repository remain under their original licenses and are not relicensed by MITNC-1.0. ArXiv open access is not treated as a reuse license.
- **Attribution:** preserve the source link, version/path pins, and license notices in this file and in the linked upstream materials.
