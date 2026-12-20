# Provenance — `looped-training-scaling`

Original archive synthesis prepared on **2026-12-20**. No upstream source code, datasets, weights, checkpoints, figures, or model artifacts are vendored. No new training, checkpoint evaluation, or serving benchmark was performed for this contribution.

## Primary sources and exact pins

| Claim area | Primary source | Exact version / license / verification |
|---|---|---|
| Full versus truncated BPTT, `(T,B)` loop accounting, effective-parameter law, and compute allocation | Xiong et al., *Truncate or Not? A Scaling Study of Looped Transformers with Truncated Backpropagation* | [arXiv:2610.26030v2](https://arxiv.org/abs/2610.26030v2), v2 dated 2026-10-20. Abstract page displays **CC BY 4.0**. Abstract and HTML sections 3–7 and appendices on FLOPs/training were checked. |
| Iso-depth recurrence-equivalence exponent and truncated-BPTT/hyperconnection case studies | Schwethelm et al., *How Much Is One Recurrence Worth? Iso-Depth Scaling Laws for Looped Language Models* | [arXiv:2604.21106v4](https://arxiv.org/abs/2604.21106v4), v4 dated 2026-10-28. Abstract page displays **CC BY 4.0**. Abstract and HTML methodology/results were checked. |
| Recurrent-depth test-time compute proof of concept | Geiping et al., *Scaling up Test-Time Compute with Latent Reasoning: A Recurrent Depth Approach* | [arXiv:2502.05171v2](https://arxiv.org/abs/2502.05171v2), v2 dated 2025-02-17. Abstract page displays **arXiv non-exclusive distribution**. |
| Ouro looped language models, learned depth allocation, and large-scale claims | Zhu et al., *Scaling Latent Reasoning via Looped Language Models* | [arXiv:2510.25741v6](https://arxiv.org/abs/2510.25741v6), v6 dated 2026-10-11. No CC/reuse license was verified on the checked abstract page; HTML full text was unavailable. |
| Stable looped architecture, depth sampling, training scaling, and test-time saturation | Prairie et al., *Parcae: Scaling Laws For Stable Looped Language Models* | [arXiv:2604.12946v1](https://arxiv.org/abs/2604.12946v1), v1 dated 2026-04-14. Abstract page displays **CC BY 4.0**. Abstract and HTML stability/scaling sections were checked. |
| LRT architecture and interleaved parallel training | Huang et al., *Latent Recurrent Transformer: Architecture Exploration, Training Strategies, and Scaling Behavior* | [arXiv:2605.26797v2](https://arxiv.org/abs/2605.26797v2), v2 dated 2026-09-01. Abstract page displays **CC BY 4.0**. Abstract and HTML architecture/training/results sections were checked. |
| Looped latent CoT and parallel supervision | Fan et al., *Bridging the Gap Between Latent and Explicit Reasoning with Looped Transformers* | [arXiv:2606.31779v2](https://arxiv.org/abs/2606.31779v2), v2 dated 2026-07-13. Abstract page displays **arXiv non-exclusive distribution**. Abstract and HTML method/results sections were checked. |
| Retrofitted recurrence, initialization, recurrence curriculum, and data mixtures | McLeish et al., *Teaching Pretrained Language Models to Think Deeper with Retrofitted Recurrence* | [arXiv:2511.07384v1](https://arxiv.org/abs/2511.07384v1), v1 dated 2025-11-10. Abstract page displays **arXiv non-exclusive distribution**. Abstract and HTML training sections were checked. |
| Parallel nonlinear-RNN training | Danieli et al., *ParaRNN: Unlocking Parallel Training of Nonlinear RNNs for Large Language Models* | [arXiv:2510.21450v2](https://arxiv.org/abs/2510.21450v2), v2 dated 2025-11-03. Abstract page displays **CC BY 4.0**. Abstract and HTML method/results sections were checked. |
| Full-bandwidth multi-pass latent feedback | Wang et al., *Full-bandwidth transformer* | [arXiv:2608.08888v2](https://arxiv.org/abs/2608.08888v2), v2 dated 2026-10-01. Abstract page displays **CC BY 4.0**. |
| Additive latent-feedback scaling and multi-pass update | Huang et al., *Latent Feedback Is a Compute and Data Amplifier* | [arXiv:2611.20404v1](https://arxiv.org/abs/2611.20404v1), v1 dated 2026-11-16. Abstract page displays **CC BY 4.0**. |
| ALF parallel training and single-pass decoding | Xiong et al., *Attention Latent Feedback* | [arXiv:2611.31154v2](https://arxiv.org/abs/2611.31154v2), v2 dated 2026-12-02. Abstract page displays **CC BY 4.0**. |
| Selective latent iterations / Think-at-Hard | Fu et al., *Think-at-Hard: Dynamic Looped Transformers for Improved Reasoning* | [arXiv:2511.08577v4](https://arxiv.org/abs/2511.08577v4), v4 dated 2026-08-28. Abstract page displays **arXiv non-exclusive distribution**. Used for the implementation map and adaptive-depth context. |
| Shallow-prefill KV reuse / SinkLoop | Zhang et al., *SinkLoop: Aligned Shallow-Prefill KV Reuse for Long-Context Recurrent-Depth Language Models* | [arXiv:2612.26528v2](https://arxiv.org/abs/2612.26528v2), v2 dated 2026-12-17. Abstract page displays **arXiv non-exclusive distribution**. Used for serving caveats and implementation provenance. |

## Implementation references and license status

| Repository | Commit pin | License / verification note |
|---|---|---|
| [seal-rg/recurrent-pretraining](https://github.com/seal-rg/recurrent-pretraining) | `1ea7220ec7eb42d13e89db0663df254d0bcdc28e` | Apache-2.0; linked from the recurrent-depth paper. |
| [mcleish7/retrofitting-recurrence](https://github.com/mcleish7/retrofitting-recurrence) | `e21042a6f4708b9f1ad2ca1f767948debe5a9289` | Apache-2.0; linked from the retrofitting paper. |
| [thu-nics/TaH](https://github.com/thu-nics/TaH) | `78ddf9a2c25713fced03a736c5746161f6ee590c` | Apache-2.0 metadata; repository description names an ICML'26 title, so paper-version correspondence should be checked before precise citation. |
| [kschwethelm/looped-lm-scaling](https://github.com/kschwethelm/looped-lm-scaling) | `46d8cc8fc71b4181e5171e8b42d8e5273e4f6c9a` | MIT; linked from the iso-depth paper. |
| [yingfan-bot/lotus](https://github.com/yingfan-bot/lotus) | `eb77e2f7909c5006f58ff0ad7cd6629b942caa9e` | MIT; linked from the LOTUS paper. |
| [apple-aiml-research/ml-pararnn](https://github.com/apple-aiml-research/ml-pararnn) | `513d75dade40843bb27ac4a521969997188b5459` | GitHub license metadata reports `NOASSERTION`; inspect the actual license before reuse. The paper's `apple/ml-pararnn` link redirects to this repository. |
| [sandyresearch/parcae](https://github.com/sandyresearch/parcae) | `4b86c2a34f6e8ca40d2f5e0bd3fc7925bf3db062` | MIT metadata; found through GitHub search. Official linkage to the Parcae paper was not independently verified, so it is not labeled official here. |
| [Joey-Zhang04/SinkLoop](https://github.com/Joey-Zhang04/SinkLoop) | `033e155f2f12bb2293e9cbef507699d61e4ee71f` | Linked from the SinkLoop abstract page; GitHub license metadata reports `NOASSERTION`, so inspect the actual license. |
| [xjxyys/ALF](https://github.com/xjxyys/ALF) | `384a7968b7cf7602af23a33ac26f344e81cde0b6` | MIT, `Copyright (c) 2026 The Authors`; ALF authors' JAX implementation. |
| [lucidrains/x-transformers](https://github.com/lucidrains/x-transformers) | `a6a46c6e02646129716da7da2542242ae0d969ca` | MIT, `Copyright (c) 2020 Phil Wang`; third-party implementation, not represented as the full-bandwidth authors' official release. |

No repository code is copied into this PR. Commit pins identify the inspected revisions; they do not assert that the repositories are maintained or that their code has been executed for this contribution.

## Verification and interpretation notes

- The Schwethelm `φ = 0.459` estimate and `[0.41,0.53]` interval are reported fit results, not universal constants. The Xiong law uses a different saturating `g(T,B)` form and should not be compared exponent-for-exponent without accounting for its compute model.
- Xiong's truncation conclusion is conditional: truncation can help with prescribed `T`, while full BPTT is favored when `T` and `B` are jointly optimized. The README preserves that distinction.
- Xiong explicitly limits its main analysis to dense models, validation loss, and `T ≤ 16`; Parcae's scaling experiments are at small model sizes; LRT uses a specific nanochat-style setup.
- The Ouro abstract was checked, but HTML full text was unavailable. No unseen experimental details are asserted from that paper.
- ArXiv abstract/HTML pages and GitHub repository metadata were checked on 2026-12-20. ArXiv open access is not treated as a reuse license, and GitHub license metadata is not a substitute for reading the actual license file.
- Searches covered looped/recurrent/latent-feedback transformer literature, paper bibliographies, arXiv records, and implementation repositories. This is a targeted research map, not a systematic review or proof of priority.

## Contribution rights and reuse

- **Maintainer authorization (2026-12-20):** the authenticated contributor requested this submission in the current session for the archive's MITNC-1.0 license. This records that contribution request; it does not assert authorization from any third party.
- **Scope:** this archive contributes original prose and links only. No upstream code, datasets, weights, checkpoints, figures, or model artifacts are vendored.
- **Upstream rights:** linked papers and repositories remain under their original licenses and are not relicensed by MITNC-1.0.
- **Attribution:** preserve source links, version/commit pins, and license notices in this file and in the linked upstream materials.
