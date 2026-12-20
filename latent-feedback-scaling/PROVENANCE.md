# Provenance — `latent-feedback-scaling`

Original archive synthesis prepared on **2026-12-20**. No upstream code, datasets, weights, checkpoints, figures, or model artifacts are vendored. All numerical results are attributed to the linked papers rather than independently reproduced here.

## Primary sources and exact pins

| Claim area | Primary source | Exact version / license / verification |
|---|---|---|
| Additive feedback equation, one-pass probability, training-cost factor, model/data grid, scaling-law fit, and reported compute/data savings | Benhao Huang et al., *Latent Feedback Is a Compute and Data Amplifier* | [arXiv:2611.20404v1](https://arxiv.org/abs/2611.20404v1), 2026-11-16. The abstract page displays **CC BY 4.0**. The abstract and HTML sections on the recurrence, training update, models/data/tuning, and scaling law were checked. |
| Sequential dependence during speculative verification, state alignment, pipelined correction, quality ceiling, and reported decoding results | Benhao Huang, Xuezhe Ma, and Hector Liu, *Feedback Shortcut: Speculative Decoding for Latent Feedback Transformers* | [arXiv:2611.28227v1](https://arxiv.org/abs/2611.28227v1), 2026-11-20. The abstract page displays **CC BY 4.0**. The abstract and HTML sections on verification, the ceiling/gap decomposition, state alignment, and correction were checked. |
| General speculative/multi-token decoding background | The archive's existing [Inference systems](../inference-systems/README.md) topic and its pinned sources | Existing archive prose; no new upstream result is asserted by this note. |
| Full-bandwidth recurrence used only to distinguish the two designs | Xi Wang et al., *Full-bandwidth transformer* | [arXiv:2608.08888v2](https://arxiv.org/abs/2608.08888v2), v2 dated 2026-10-01; abstract page displays **CC BY 4.0**. Its GLU equation is not substituted for the scaling paper's additive equation. |

## Verification and interpretation notes

- The `p = 0.15` value is the probability of a one-pass training update in the scaling paper. The reported `c ≈ 1.20–1.27` is that paper's additional training-cost factor across its four model sizes.
- The 48% and 47% figures are the paper's reported maxima in its evaluated grid. The README retains the scarce-unique-data exception and does not turn them into general guarantees.
- The 778M statement concerns the fitted scaling law's held-out prediction/check. It is not presented as an independent replication of a 778M training run.
- Feedback Shortcut's `10^-4` bits-per-byte figure is on Paloma in the authors' evaluation. The 2.4–2.8× range and approximately 2% extra training compute are also paper-specific claims.
- No independent training, checkpoint evaluation, or serving-engine benchmark was run for this contribution.

## Search record

ArXiv API and GitHub searches on 2026-12-20 covered `latent feedback`, `latent-feedback`, `full-bandwidth transformer`, `Attention Latent Feedback`, and related transformer/feedback variants. The search was used to identify the recent literature, not as a systematic priority review or proof that no earlier work exists.

## Contribution rights and reuse

- **Maintainer authorization (2026-12-20):** the authenticated contributor requested this submission in the current session for the archive's MITNC-1.0 license. This records that contribution request; it does not assert authorization from any third party.
- **Scope:** this archive contributes original prose and links only. No upstream code, datasets, weights, checkpoints, figures, or model artifacts are vendored.
- **Upstream rights:** linked papers remain under their original licenses and are not relicensed by MITNC-1.0. ArXiv open access is not treated as a reuse license.
- **Attribution:** preserve the source links, version pins, and license notices in this file and in the linked upstream materials.
