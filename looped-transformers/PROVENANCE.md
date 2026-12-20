# Provenance — `looped-transformers`

Original archive synthesis prepared on **2026-12-20**. No upstream source code, datasets, weights, checkpoints, figures, or model artifacts are vendored. All experimental results are attributed to the linked papers; no new training or replication was performed for this contribution.

## Primary sources and exact pins

| Claim area | Primary source | Exact version / license / verification |
|---|---|---|
| Recurrent depth and adaptive halting | Dehghani et al., *Universal Transformers* | [arXiv:1807.03819v3](https://arxiv.org/abs/1807.03819v3), v3 dated 2019-03-05. Abstract page displays **arXiv non-exclusive distribution**. |
| Feedback memory across positions and layers | Fan et al., *Addressing Some Limitations of Transformers with Feedback Memory* | [arXiv:2002.09402v3](https://arxiv.org/abs/2002.09402v3), v3 dated 2021-01-25. Abstract page displays **arXiv non-exclusive distribution**. |
| Looped transformers as programmable computers | Giannou et al., *Looped Transformers as Programmable Computers* | [arXiv:2301.13196v1](https://arxiv.org/abs/2301.13196v1), v1 dated 2023-01-30. Abstract page displays **arXiv non-exclusive distribution**. |
| Large-scale recurrent-depth proof of concept | Geiping et al., *Scaling up Test-Time Compute with Latent Reasoning: A Recurrent Depth Approach* | [arXiv:2502.05171v2](https://arxiv.org/abs/2502.05171v2), v2 dated 2025-02-17. Abstract page displays **arXiv non-exclusive distribution**. |
| Ouro looped language models and depth allocation | Zhu et al., *Scaling Latent Reasoning via Looped Language Models* | [arXiv:2510.25741v6](https://arxiv.org/abs/2510.25741v6), v6 dated 2026-10-11. No CC/reuse license was verified on the checked abstract page; HTML full text was unavailable. |
| Iso-depth recurrence-equivalence law | Schwethelm et al., *How Much Is One Recurrence Worth? Iso-Depth Scaling Laws for Looped Language Models* | [arXiv:2604.21106v4](https://arxiv.org/abs/2604.21106v4), v4 dated 2026-10-28. Abstract page displays **CC BY 4.0**. Abstract and HTML methodology/results were checked. |
| Forward/backward loop and truncated-BPTT scaling | Xiong et al., *Truncate or Not? A Scaling Study of Looped Transformers with Truncated Backpropagation* | [arXiv:2610.26030v2](https://arxiv.org/abs/2610.26030v2), v2 dated 2026-10-20. Abstract page displays **CC BY 4.0**. Abstract and HTML sections 3–7 were checked. |
| Stable looped architecture and test-time scaling | Prairie et al., *Parcae: Scaling Laws For Stable Looped Language Models* | [arXiv:2604.12946v1](https://arxiv.org/abs/2604.12946v1), v1 dated 2026-04-14. Abstract page displays **CC BY 4.0**. Abstract and HTML stability/scaling sections were checked. |
| Full-bandwidth latent-feedback recurrence | Wang et al., *Full-bandwidth transformer* | [arXiv:2608.08888v2](https://arxiv.org/abs/2608.08888v2), v2 dated 2026-10-01. Abstract page displays **CC BY 4.0**. |
| Latent-feedback compute/data scaling | Huang et al., *Latent Feedback Is a Compute and Data Amplifier* | [arXiv:2611.20404v1](https://arxiv.org/abs/2611.20404v1), v1 dated 2026-11-16. Abstract page displays **CC BY 4.0**. |
| Attention Latent Feedback | Xiong et al., *Attention Latent Feedback* | [arXiv:2611.31154v2](https://arxiv.org/abs/2611.31154v2), v2 dated 2026-12-02. Abstract page displays **CC BY 4.0**. |
| Latent Recurrent Transformer and interleaved training | Huang et al., *Latent Recurrent Transformer: Architecture Exploration, Training Strategies, and Scaling Behavior* | [arXiv:2605.26797v2](https://arxiv.org/abs/2605.26797v2), v2 dated 2026-09-01. Abstract page displays **CC BY 4.0**. |
| Temporal middle-layer recurrence | Cai et al., *T2MLR: Transformer with Temporal Middle-Layer Recurrence* | [arXiv:2607.15178v2](https://arxiv.org/abs/2607.15178v2), v2 dated 2026-07-17. Abstract page displays **CC BY 4.0**. |
| Looped latent reasoning and parallel supervision | Fan et al., *Bridging the Gap Between Latent and Explicit Reasoning with Looped Transformers* | [arXiv:2606.31779v2](https://arxiv.org/abs/2606.31779v2), v2 dated 2026-07-13. Abstract page displays **arXiv non-exclusive distribution**. |
| Latent two-hop/compositionality critique | Chandradevan & Ghosh, *Depth Without Composition: Why Pretrained Looped Language Models Fail Latent Two-Hop Reasoning* | [arXiv:2612.17704v1](https://arxiv.org/abs/2612.17704v1), v1 dated 2026-12-10. Abstract page displays **CC BY 4.0**. |
| Pruning costs in looped language models | Nain et al., *The Cost of Pruning Looped Language Models* | [arXiv:2612.20448v1](https://arxiv.org/abs/2612.20448v1), v1 dated 2026-12-13. Abstract page displays **arXiv non-exclusive distribution**. |
| Channel dominance and looped dynamics | Wang & Xu, *The Dynamics of Channel Dominance in Looped Transformers* | [arXiv:2612.21667v2](https://arxiv.org/abs/2612.21667v2), v2 dated 2026-12-17. Abstract page displays **arXiv non-exclusive distribution**. |
| Shallow-prefill KV reuse / SinkLoop | Zhang et al., *SinkLoop: Aligned Shallow-Prefill KV Reuse for Long-Context Recurrent-Depth Language Models* | [arXiv:2612.26528v2](https://arxiv.org/abs/2612.26528v2), v2 dated 2026-12-17. Abstract page displays **arXiv non-exclusive distribution**. |

## Verification and interpretation notes

- ArXiv abstract pages and, where available, HTML full text were checked on 2026-12-20. The Ouro paper's HTML version was unavailable; its claims are limited to the verified abstract record.
- The iso-depth study uses `N_eff = N_once + r^φ N_rec`; the forward/backward-loop study uses a different saturating effective-parameter coefficient. Their exponents are not measurements of one universal constant.
- The `φ = 0.459` estimate has a reported 95% block-bootstrap CI of `[0.41,0.53]`. The README retains the paper's matched-compute and downstream-uncertainty qualifications.
- The forward/backward-loop paper explicitly limits its main conclusions to dense models, validation loss, and `T ≤ 16`; those limitations are not removed in this synthesis.
- Recent critique and serving papers are included as counterevidence and implementation considerations, not as proof that every looped architecture fails or that every serving approximation is valid.
- Searches covered looped/recurrent/latent-feedback transformer titles, bibliographies of the primary papers, arXiv records, and GitHub implementation links. This is a targeted map, not a systematic priority review or proof that no earlier work exists.

## Contribution rights and reuse

- **Maintainer authorization (2026-12-20):** the authenticated contributor requested this submission in the current session for the archive's MITNC-1.0 license. This records that contribution request; it does not assert authorization from any third party.
- **Scope:** this archive contributes original prose and links only. No upstream code, datasets, weights, checkpoints, figures, or model artifacts are vendored.
- **Upstream rights:** linked papers remain under their original licenses and are not relicensed by MITNC-1.0. ArXiv open access is not treated as a reuse license.
- **Attribution:** preserve the source links, version pins, and license notices in this file and in the linked upstream materials.
