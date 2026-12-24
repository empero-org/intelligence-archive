# Provenance -- Residual stream expansion in practice

## Scope

This note covers the common-ground comparison of mHC (mHC-lite), Block AttnRes, and Gated Residuals in *Residual Stream Expansion in Practice: Costs, Trade-offs, and Embedding Skip Connections* (arXiv:2612.36000v1), together with Embedding Skip Connections (ESC). It summarizes reported loss gains, learning-rate sensitivity, seed variance, training and inference overhead, and the paper's ESC results and limits.

Boundary with existing archive material, checked 2026-12-24: no `residual-stream-expansion/` folder existed in the archive. The individual methods and their source provenance are covered in `../mhc-residual/` (Hyper-Connections, mHC, mHC-lite, residual-stream stabilization), `../block-attention-res/` (AttnRes, Block AttnRes, ResFormer), `../mhar-msar/` (multi-head and multi-stream residual attention), `../mudd-family/` (MUDD and MUDDFormer), and `../residual-foundations/` (residual connections, streams, skip scaling, and normalization placement). The `pretrain-index/architecture/residual-normalization/` category holds related technique entries (MHAR, LayerScale/CAIT, nGPT, Pre-LN RMSNorm, zero-centered RMSNorm, dynamic Tanh/Derf). This note links those folders rather than repeating their mechanism provenance, and focuses on the 2026-12-21 common comparison and ESC.

## Primary source and exact pin

| Item | Detail |
|---|---|
| Primary paper | Natalie Abreu, Artidoro Pagnoni, Maryam Fazel-Zarandi, Mike Lewis, Shruti Bhosale, Sujan Gonugondla, Shashank Rajput, *Residual Stream Expansion in Practice: Costs, Trade-offs, and Embedding Skip Connections* |
| Pin | [arXiv:2612.36000v1](https://arxiv.org/abs/2612.36000v1), submitted 21 December 2026 (v1) |
| Retrieval | arXiv abstract page and HTML full text (`https://arxiv.org/html/2612.36000v1`) retrieved 2026-12-24 |
| License | **CC BY 4.0** (displayed on the arXiv abstract page as `https://creativecommons.org/licenses/by/4.0/`) |
| Material used | Paraphrased summary, reported numeric results, and original commentary only. No paper text, figures, tables, code, datasets, weights, checkpoints, or other artifacts are vendored. |

Related works listed in the README references were taken from the paper's bibliography and pinned to the arXiv identifiers and commit hashes printed there (2409.19606, 2512.24880, 2601.05732, 2603.15031, 2608.30320, 2402.02622, 2410.17897, 2605.06216, 2609.32534, 2607.14530, 2607.27230, 2611.05984, 2610.18809; modded-nanogpt commit `e59ae87`; nanochat commit `aa530cd`; SATFormer in TMLR 2026). They were not separately retrieved, inspected, or license-audited for this note; their mechanisms and provenance are covered in the linked archive topic notes where available.

## Verification performed

- Retrieved the arXiv abstract page and HTML full text for arXiv:2612.36000v1; read the abstract, introduction, related work, comparison setup, results, discussion, ESC sections, conclusion, appendices A-F, and Tables 1, 9, 10, and 11 as retrieved on 2026-12-24.
- Checked the license displayed on the arXiv abstract page (CC BY 4.0).
- Did not run training, inference, or kernel code; did not download or vendor model weights, checkpoints, datasets, figures, logs, or source code.
- Numeric statements in the README are transcribed from the paper's text and tables at v1. Percentages and overhead values are the authors' reported results under their own settings.

## Reproducibility and verification limits

- Single v1 preprint; all results are author-reported and none was independently replicated for this note.
- Most runs use a single seed shared across methods; seed variance was measured only at 500M parameters and 100 TPP with three seeds (final loss varies by 0.007-0.015 across seeds; same-seed method-vs-baseline gaps vary by at most 0.01).
- Dense models only; no mixture-of-experts and no pipeline parallelism. Overhead measurements are on NVIDIA GB300 GPUs and are implementation-specific; the authors describe them as a reference for overhead considerations, not a ground-truth quantitative comparison.
- mHC results use the mHC-lite permutation parameterization with `n = 4`, not the original Sinkhorn-constrained mHC. Extensions such as xHC, SimpleHC, Single-Pass mHC, Multi-Head Attention Residuals, and Linear Depth Memory are discussed as related work only and are not evaluated.
- The 30B Gated Residual (`n = 4`) overhead is estimated from a 4096-token-per-GPU run because the 8192-token configuration ran out of memory; some 6B measurements were taken in separate allocations (accurate to 1-2 points per the paper).
- The learning-rate shift at 20 TPP (best rate 2-3 times lower than the baseline's) is reported but not explained; it largely disappears at 100 TPP. At 100 TPP a few optima remain at the edge of the sweep, and ESC variants use smaller sweeps, so their optimum is not always bracketed (Table 4).
- Block AttnRes with `N ≈ 4` plus ESC did not improve over `N ≈ 4` at 20 TPP; at 3B an initial ESC scale of 0.65 was used because an initial scale of 1 degraded training. Whether the ESC gain persists or narrows at larger scale is stated by the paper as requiring further validation.
- The learned embedding-use analysis (routing coefficients and input-norm shares) is observational and does not by itself establish a causal mechanism for the loss gains.
- ESC is not a new mechanism: the paper records prior use of a normalized embedding skip with learned per-layer scalars in modded-nanogpt (commit `e59ae87`, November 2024) and nanochat (commit `aa530cd`, January 2026); the paper's contribution is systematic evaluation up to 6B parameters with measured overhead and composition with residual-stream expansion.
- The paper reports validation loss and bits per byte on held-out DCLM data (Appendix F), not downstream benchmark scores.

## Contribution rights and reuse

- **Maintainer authorization (2026-12-24):** the maintainer requested a research note on the residual-stream expansion comparison (arXiv:2612.36000v1) for the Intelligence Archive, with exact source pins, license records, and verification caveats. This original note and its metadata are authorized for contribution under **MIT + NO CLAUDE License (MITNC-1.0)**.
- **Scope:** original prose, tables, links, and commentary only. No upstream code, datasets, figures, weights, checkpoints, logs, PDFs, or benchmark/canary tasks are vendored.
- **Upstream rights:** the primary paper is CC BY 4.0; attribution is given and the paper is not relicensed. Related works remain under their own original terms; their identifiers are recorded as declared metadata from the paper's bibliography, not as a rights clearance.
- **Attribution:** preserve the arXiv identifier and version, authors, title, URL, and license label in this file and in the README references. Do not copy paper text, tables, figures, or code without an applicable license or permission.
- **Verification boundary:** source-verified secondary synthesis of one v1 preprint, not an independent implementation or benchmark reproduction.
