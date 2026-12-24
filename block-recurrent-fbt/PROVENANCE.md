# Provenance -- Block Recurrent Full-Bandwidth Transformer

## Scope

This note covers *Block Recurrent Full-Bandwidth Transformer* (Block FBT), an alphaXiv preprint that extends the full-bandwidth transformer (FBT) family with block-level latent recurrence so that speculative decoding can verify a block of drafts in one forward pass. It summarizes the mechanism, training and evaluation setup, reported accuracy and speed, drafter dependence, ablations, and limits.

Boundary with existing archive material, checked 2026-12-24: no `block-recurrent-fbt/` folder existed in the archive. The FBT recurrence, its multi-pass training schedule, the Feedback Shortcut pipelined-correction alternative, and related latent-feedback variants are covered in `../latent-feedback/`; speculative and multi-token decoding background is in `../inference-systems/`; looped and recurrent transformer context is in `../looped-transformers/`. This note focuses on the Block FBT extension and links those folders rather than repeating their source provenance.

## Primary source and exact pin

| Item | Detail |
|---|---|
| Primary paper | Max Yu, Zheyang Xiong, Xi Wang, *Block Recurrent Full-Bandwidth Transformer* |
| Venue and version | alphaXiv preprint, v2 (alphaXiv exclusive; not on arXiv at retrieval) |
| Publication date | Submitted 23 December 2026 |
| Identifiers | alphaXiv ID `2612.block-recurrent-full-bandwidth-transformer`; DOI [10.83249/n61d-w517](https://doi.org/10.83249/n61d-w517); [alphaXiv page](https://www.alphaxiv.org/abs/2612.block-recurrent-full-bandwidth-transformer) |
| Retrieval | alphaXiv abstract page, full HTML page (metadata, paper summary, author-thread embed, and AI overview), and PDF text retrieved 2026-12-24 |
| License | No Creative Commons license is displayed on the alphaXiv page. The page's license field points to alphaXiv's submission policy, which states that authors keep copyright and grant alphaXiv a non-exclusive, perpetual, and irrevocable license to host, distribute, and preserve the paper, and that authors may optionally release a version under a Creative Commons license. None of the optional CC licenses (CC BY 4.0, CC BY-SA 4.0, CC BY-NC-SA 4.0, CC BY-NC-ND 4.0, CC0 1.0) is shown for this paper. |
| Material used | Original prose, a reported-results table, and commentary. No paper text, figures, tables, code, datasets, weights, checkpoints, or other artifacts are vendored. |

The author's X thread (Max Y, @waxhn, 23 December 2026) was used as a discovery pointer and to record the release status: it says arXiv, code, and weights are coming later. Its technical claims were not used as a source; the numbers and statements in the note come from the paper's text, tables, and appendices. The alphaXiv page's AI overview was not used as a source.

Related works listed in the README references were taken from the paper's bibliography and pinned to the identifiers printed there (2608.08888v2, 2611.28227v1, 2203.07852, 2607.15178v2, 2605.26797v2, 2611.31154v2, 2611.29843v1, 2610.25076v1, 2610.38331, 2503.01840, plus the ByteDance Seed Recycler report, nanochat, DFlash 2, Qwen3.5, ClimbMix, OpenMathInstruct-2, GSM8K, MATH-500, and DeepSeek-V3 MTP). They were not separately retrieved or license-audited for this note; the FBT, Feedback Shortcut, and related latent-feedback sources are covered in `../latent-feedback/PROVENANCE.md`.

## Verification performed

- Retrieved the alphaXiv abstract page and full HTML page; checked the title, authors, publication date, DOI, alphaXiv ID, and license field.
- Retrieved the PDF text and read the introduction, method, experiment setup, results and Table 1, speed and compute discussion, drafter dependence, ablations, limitations, and the relevant appendices.
- Did not run training, fine-tuning, drafting, speculative decoding, or evaluation code; did not inspect code or weights because none were released at retrieval.
- Numeric values in the README are transcribed from the paper's text and Table 1. The accuracy table's task-level numbers are reported as printed; averages and point differences follow the paper's own summary statements where quoted.

## Reproducibility and verification limits

- Single alphaXiv v2 preprint, not peer-reviewed in this archive's record; no arXiv version, code, or weights were available at retrieval (23-24 December 2026).
- No independent replication. The paper reports one seed per run; paired seed noise on loss gaps is about 1-2e-4 bits per byte, and accuracy standard error is up to 2.1 points.
- Experiments go up to 897M parameters (196M and 897M for the main comparison; 74M and 126M for ablations) and evaluate math after OpenMathInstruct-2 fine-tuning. Larger models and other domains (code, open-ended chat) are untested.
- Block FBT loses accuracy relative to serial FBT under speculative decoding by design; the paper reports 0.6 and 1.9 point average losses at two and four drafts and task-specific reversals (for example, GSM8K at 897M: 48.2 versus the transformer's 48.7). It does not establish a universal speedup or accuracy win across hardware, serving engines, drafters, or workloads.
- Throughput is measured on one H100 using GPU kernel time only, on GSM8K prompts, at batch sizes 1 to 512; it does not include host-inclusive wall-clock time or other hardware.
- The served distribution is drafter-dependent because accepted drafts set block boundaries; the paper derives the mixture over layouts in Appendix A and notes that teacher-forced scoring gives exact likelihoods for greedy drafts while sampled drafts give bounds.
- The drafter's block layout had lower loss than random layouts, but its lead over smoothed random layouts is within noise at three and four drafts; the paper states that the realized layout matters without establishing the causal reason.
- The alphaXiv page's AI overview and the author's X thread are not technical sources; the X thread's "1-2% accuracy" phrasing is a rounded summary and the note uses the paper's reported 0.6 and 1.9 point average losses instead.
- No paper text, figures, tables, code, datasets, weights, or artifacts are vendored.

## Contribution rights and reuse

- **Maintainer authorization (2026-12-24):** the maintainer requested a research note on the Block Recurrent Full-Bandwidth Transformer paper for the Intelligence Archive, with exact source pins, license status, and verification caveats. This original note and its metadata are authorized for contribution under **MIT + NO CLAUDE License (MITNC-1.0)**.
- **Scope:** original prose, one reported-results table, links, and commentary only. No upstream code, datasets, figures, weights, checkpoints, logs, PDFs, or benchmark/canary tasks are vendored.
- **Upstream rights:** the primary paper is an alphaXiv exclusive; no Creative Commons license is declared, and alphaXiv's hosting license does not grant reuse rights. The paper is cited and paraphrased with attribution only; its text, tables, and figures are not reproduced. Related works remain under their own original terms.
- **Attribution:** preserve the alphaXiv identifier, DOI, authors, title, URL, publication date, and license status in this file and in the README references. Do not copy paper text, tables, figures, or code without an applicable license or permission.
- **Verification boundary:** source-verified secondary synthesis of one alphaXiv v2 preprint, not an independent implementation or benchmark reproduction.
