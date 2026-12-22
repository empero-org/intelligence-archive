# Provenance — OmegaLoop

## Source and exact pins

- **Paper:** Jingbo Zhou, Huan Ma, Xinjiang Lu, Yihao Lv, Zhenghai Chen, Peixu Wang, Hua Wu, and Haifeng Wang, *OmegaLoop: Towards Scalable Deep Looping in Language Models*, arXiv:2612.35519v1, submitted **21 December 2026**.
  - Abstract: <https://arxiv.org/abs/2612.35519v1>
  - HTML: <https://arxiv.org/html/2612.35519v1>
  - PDF: <https://arxiv.org/pdf/2612.35519v1>
  - PDF SHA-256: `49a29eea6c3f5d8a2fb56af36c767f9afae0b77aba0697ab2c4cc4a7e01acbb0`.
  - License displayed on the paper: **CC BY 4.0** (<https://creativecommons.org/licenses/by/4.0/>).
- **Discovery post:** X post by **Rosinality (@rosinality)**, created **2026-12-22 14:00:52 UTC**: <https://x.com/rosinality/status/2135375020436185410>. Retrieved through the FxTwitter API: <https://api.fxtwitter.com/rosinality/status/2135375020436185410>. This is a secondary discovery pointer only; no post text or images are reproduced.
- **Code:** no paper-linked implementation repository was identified in the reviewed paper or abstract page. The paper's references include a modded-nanogpt Track 3 link, but that is a benchmark reference, not an OmegaLoop release.

## Verification performed

- Retrieved the X post through the FxTwitter API and inspected its text and outbound link. Did not reproduce the post or its images.
- Retrieved the arXiv abstract, HTML full text, and PDF. Inspected the abstract, method, experiments, ablations, and conclusion. Computed the PDF SHA-256 listed above.
- Checked the paper's displayed license and searched the reviewed text for a code-release link; none was identified.
- Did **not** run training, inference, or decoding benchmarks. Did **not** download model weights, checkpoints, datasets, or result logs into the archive. No upstream paper PDF, post text/images, code, datasets, figures, weights, checkpoints, logs, or benchmark/canary tasks are vendored here.

## Reproducibility and verification limits

- All NLL, downstream, RULER, speculative-decoding, and latency figures are **author-reported and configuration-specific**, not independently reproduced measurements.
- The main evidence is one 4.8B-parameter MoE model with about 0.46B active parameters, pretrained on 100B tokens. The authors list larger-scale studies as future work.
- OmegaLoop is one checkpoint serving multiple depths; it trails fixed-depth CLR baselines at matched depths in NLL and downstream average. The depth gains should not be read as a claim that looping dominates fixed-depth training at equal compute.
- The SRP training comparison uses one seed per configuration. The PLT-style shifted-input ablation changes both the current-token representation and the normalization of the two inputs, so their individual contributions remain unresolved.
- ASD uses a jointly trained drafter and reports speedups relative to the same target without ASD. Absolute throughput is highest at the shallowest target depth.
- SRP latency and end-to-end speedups are measured on the paper's hardware and settings. Sequential prefill limits request-level gains for shorter outputs.
- The paper does not reuse KV caches across loops in its experiments. Cache reuse is discussed separately in an appendix and is not part of the reported main results.
- No paper-linked code repository was identified. Public accessibility of the paper is not treated as a code license.

## Contribution rights and reuse

- **Maintainer authorization (2026-12-22):** the maintainer requested research and a PR for the linked X post and approved proceeding with original summaries and explicit caveats. This original note and its metadata are authorized for contribution under **MIT + NO CLAUDE License (MITNC-1.0)**.
- **Scope:** original prose, source pins, and commentary only. No upstream paper PDF, post text/images, code, datasets, figures, weights, checkpoints, logs, or benchmark/canary tasks are vendored.
- **Upstream rights:** the paper is **CC BY 4.0**. The X post is used only as a discovery pointer; no separate reuse license is asserted for the post. All third-party rights remain with their owners; this contribution does not relicense or redistribute them.
- **Attribution:** preserve the full paper citation, arXiv version, HTML/PDF URLs, PDF hash, post URL, and license caveats listed above. Do not copy paper text, tables, figures, code, or other upstream artifacts without an applicable license or permission.
- **Verification boundary:** this is source-verified secondary commentary, not an independent implementation or benchmark reproduction. Reported experimental claims remain the authors' claims.
