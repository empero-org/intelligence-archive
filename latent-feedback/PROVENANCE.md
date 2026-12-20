# Provenance — `latent-feedback`

Original archive synthesis prepared on **2026-12-20**. No upstream source code, datasets, weights, checkpoints, figures, or model artifacts are vendored. The papers and repositories below are linked for attribution and further reading; their rights remain under their original licenses.

## Primary sources and exact pins

| Claim area | Primary source | Exact version / license / verification |
|---|---|---|
| Full-bandwidth recurrence, GLU fusion, scheduled multi-pass training, and reported decoding cost | Xi Wang et al., *Full-bandwidth transformer* | [arXiv:2608.08888v2](https://arxiv.org/abs/2608.08888v2), v2 dated 2026-10-01. The abstract page displays **CC BY 4.0**. Sections 3.1–3.2 and the experiments were checked in the HTML version. |
| Compute/data amplifier, additive feedback equation, model ladder, and reported savings | Benhao Huang et al., *Latent Feedback Is a Compute and Data Amplifier* | [arXiv:2611.20404v1](https://arxiv.org/abs/2611.20404v1), 2026-11-16. The abstract page displays **CC BY 4.0**. The abstract and HTML sections on the recurrence, training, and scaling law were checked. |
| Speculative-decoding stand-ins and Feedback Shortcut | Benhao Huang, Xuezhe Ma, and Hector Liu, *Feedback Shortcut: Speculative Decoding for Latent Feedback Transformers* | [arXiv:2611.28227v1](https://arxiv.org/abs/2611.28227v1), 2026-11-20. The abstract page displays **CC BY 4.0**. The abstract and HTML sections on verification and correction were checked. |
| Temporal residual, retrofit configuration, and hidden-reasoning experiment | Ziyang Cai, Xingyu Zhu, and Sanjeev Arora, *The Temporal Residual: Fast and Effective Retrofitting of Latent Feedback into Pretrained Language Models* | [arXiv:2611.29843v1](https://arxiv.org/abs/2611.29843v1), 2026-11-23. The abstract page displays the **arXiv non-exclusive distribution license**, not CC BY. The abstract and HTML sections 2 and 5–6 were checked. |
| Attention Latent Feedback (ALF), cross-position read path, and reported MoE results | Xuyuan Xiong et al., *Attention Latent Feedback* | [arXiv:2611.31154v2](https://arxiv.org/abs/2611.31154v2), v2 dated 2026-12-02. The abstract page displays **CC BY 4.0**. The abstract and HTML results sections were checked. |

## Implementation references (linked, not vendored)

| Repository | Pin and license | Use in this note |
|---|---|---|
| [xjxyys/ALF](https://github.com/xjxyys/ALF) | Commit [`384a7968b7cf7602af23a33ac26f344e81cde0b6`](https://github.com/xjxyys/ALF/tree/384a7968b7cf7602af23a33ac26f344e81cde0b6); **MIT**, `Copyright (c) 2026 The Authors` | Official JAX training/evaluation implementation named by the ALF paper's repository README. No code is copied here. |
| [lucidrains/x-transformers](https://github.com/lucidrains/x-transformers) | Commit [`a6a46c6e02646129716da7da2542242ae0d969ca`](https://github.com/lucidrains/x-transformers/tree/a6a46c6e02646129716da7da2542242ae0d969ca); **MIT**, `Copyright (c) 2020 Phil Wang` | Third-party implementation containing `x_transformers/full_bandwidth.py`; not represented as the paper authors' official code and no code is copied here. |

## Search and verification record

- ArXiv API searches on 2026-12-20 included `all:"latent feedback"`, `all:"latent-feedback"`, `all:"feedback in latent space"`, `all:"latent space feedback"`, title searches, and queries combined with `transformer`, `language`, and `pretraining`. GitHub repository and code searches included `latent-feedback`, `full-bandwidth transformer`, and `"Attention Latent Feedback"`.
- These searches found the recent language-model cluster listed above and unrelated uses in control, communications, and robotics. They are **not a systematic priority review** and do not prove that no earlier or differently named work exists.
- Abstract pages and HTML full text were fetched for the five papers. Numerical results are reported as the authors' claims; no training run, checkpoint evaluation, or independent replication was performed for this archive contribution.
- The full-bandwidth paper's exact fusion equation is quoted in the README with attribution. The scaling paper's additive recurrence is a different design and must not be substituted for that equation.

## Contribution rights and reuse

- **Maintainer authorization (2026-12-20):** the authenticated contributor requested this submission in the current session for the archive's MITNC-1.0 license. This records that contribution request; it does not assert authorization from any third party.
- **Scope:** this archive contributes original prose and links only. No upstream code, datasets, weights, checkpoints, figures, or model artifacts are vendored.
- **Upstream rights:** linked papers and repositories remain under their original licenses and are not relicensed by MITNC-1.0. ArXiv open access is not treated as a reuse license.
- **Attribution:** preserve the source links, version pins, and license notices in this file and in the linked upstream materials.
