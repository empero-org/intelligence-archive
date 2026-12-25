# Provenance -- RoPE and context extension

## Scope

This note is original coverage of the technique id `rope-and-context-extension`, which the `pretrain-index` edge graph cites 30 times; the mirror entry was re-included after local correction. It covers rotary position embeddings (RoPE) and the families that extend a RoPE model's usable context window: position interpolation, frequency scaling, base-frequency increase, searched per-dimension rescaling, and staged extension, plus implementation pitfalls.

Boundary with existing archive material, checked 2026-12-24: no `rope-and-context-extension/` folder existed. The mirror entry with this id was excluded from the `pretrain-index/architecture` mirror and later re-included after local correction; the correction is recorded in `../pretrain-index/architecture/PROVENANCE.md` and is not reproduced here as content. The note links the mirrored positional-encoding entries (LongRoPE, dynamic YaRN window warmup, NoPE/iRoPE, multimodal RoPE, T5 relative position bias, path attention Householder PE) and the RoPE scaling-law entry rather than repeating their pins. Staged length training is covered in `../sequence-length-curriculum/`.

## Primary sources and exact pins

All items were retrieved from arXiv on 2026-12-24. Version numbers, publication and update dates, author lists, and licenses below were read from the arXiv abstract pages and the arXiv API for the exact versions listed.

| Source | Pin | License |
|---|---|---|
| Su et al., *RoFormer: Enhanced Transformer with Rotary Position Embedding* | arXiv:2104.09864v5, published 2021-04-20, updated 2023-11-08 | CC BY-NC-ND 4.0 |
| Chen et al., *Extending Context Window of Large Language Models via Positional Interpolation* | arXiv:2306.15595v2, published 2023-06-27, updated 2023-06-28 | CC BY 4.0 |
| Peng et al., *YaRN: Efficient Context Window Extension of Large Language Models* | arXiv:2309.00071v3, published 2023-08-31, updated 2026-02-06 | CC BY 4.0 |
| Roziere et al., *Code Llama: Open Foundation Models for Code* | arXiv:2308.12950v3, published 2023-08-24, updated 2024-01-31 | CC BY 4.0 |
| Ding et al., *LongRoPE: Extending LLM Context Window Beyond 2 Million Tokens* | arXiv:2402.13753v1, published 2024-02-21 | CC BY-NC-ND 4.0 |
| Shang et al., *LongRoPE2: Near-Lossless LLM Context Window Scaling* | arXiv:2502.20082v1, published 2025-02-27 | CC BY-NC-ND 4.0 |
| Liu et al., *Scaling Laws of RoPE-based Extrapolation* | arXiv:2310.05209v2, published 2023-10-08, updated 2024-03-13 | arXiv non-exclusive distribution 1.0 |
| Meta AI, *The Llama 3 Herd of Models* | arXiv:2407.21783v3, published 2024-07-31, updated 2024-11-23 | arXiv non-exclusive distribution 1.0 |
| DeepSeek-AI, *DeepSeek-V3 Technical Report* | arXiv:2412.19437v2, published 2024-12-27, updated 2025-02-18 | arXiv non-exclusive distribution 1.0 |
| Fu et al., *Data Engineering for Scaling Language Models to 128K Context* | arXiv:2402.10171v1, published 2024-02-15 | CC BY 4.0 |
| Gao et al., *How to Train Long-Context Language Models (Effectively)* | arXiv:2410.02660v4, published 2024-10-03, updated 2025-12-03 | arXiv non-exclusive distribution 1.0 |

NTK-aware scaling is a community method (bloc97, LocalLLaMA, 2023) with no peer-reviewed pin; the Code Llama report notes it as concurrent work in a footnote. It is described only as cited by later papers and is not given an arXiv pin here.

## Verification performed

- Queried the arXiv API for each identifier and confirmed title, author list, version, publication date, update date, and comment field.
- Read the arXiv abstract pages for each identifier to record the displayed license.
- Read the abstract text of each paper for the reported results quoted in the README; for RoPE, position interpolation, YaRN, LongRoPE, LongRoPE2, Code Llama, the RoPE scaling-law paper, Llama 3, DeepSeek-V3, and the two long-context data studies, the numbers in the README come from the abstracts unless a section is named.
- Read the Code Llama HTML text to confirm the base change from 10,000 to 1,000,000, the 16,384-token long-context fine-tuning stage, and the 10,000-step default (11,000 for 34B, 3,000 for Code Llama 7B).
- Read the Llama 3 HTML text to confirm the 500,000 RoPE base in Table 3, the six-stage 8K-to-128K context growth for the 405B model, and the approximately 800B long-context tokens.
- Read the DeepSeek-V3 HTML text to confirm the YaRN extension in two 1,000-step phases from 4K to 32K to 128K, the `s = 40`, `alpha = 1`, `beta = 32` settings, the temperature term `sqrt(t) = 0.1 ln(s) + 1`, and its application only to the decoupled shared key.
- Did not run any model, fine-tuning, or evaluation code; did not inspect upstream code repositories; did not verify any third-party repository license.

## Reproducibility and verification limits

- No result was independently reproduced. Every quantitative claim is author-reported at the cited version and scale.
- The papers use different base models (LLaMA2, LLaMA3, Mistral, Phi3, Code Llama), different fine-tuning budgets, and different evaluation protocols; their numbers are not directly comparable.
- Several sources are under CC BY-NC-ND 4.0 (RoFormer, LongRoPE, LongRoPE2). They are cited and paraphrased with attribution only; no text, table, figure, or code is reproduced, so the non-derivative term is not engaged by this note.
- Several sources are under the arXiv non-exclusive distribution license (Llama 3, DeepSeek-V3, the RoPE scaling-law paper, ProLong). No text or artifact is reproduced from them.
- The critical-dimension discussion is a summary of the cited analysis, not a new derivation; the note does not check the derivation.
- The "effective versus nominal context" caution is a summary of the evaluation arguments in the cited long-context papers, not an independent evaluation.
- No paper text, figures, tables, code, datasets, weights, checkpoints, or artifacts are vendored.

## Contribution rights and reuse

- **Maintainer authorization (2026-12-24):** the maintainer asked for notes on the most-cited unmirrored technique ids in the archive's concept graph, starting with the top cluster. This original note and its metadata are authorized for contribution under **MIT + NO CLAUDE License (MITNC-1.0)**.
- **Scope:** original prose, one summary table, links, and commentary only. No upstream code, datasets, figures, weights, checkpoints, logs, PDFs, or benchmark/canary tasks are vendored.
- **Upstream rights:** the cited papers remain under their own licenses listed above. They are cited and paraphrased with attribution only. The CC BY-NC-ND papers are not reproduced or adapted.
- **Attribution:** preserve the arXiv identifier, version, authors, title, publication date, and license for each cited source in this file and in the README references.
- **Verification boundary:** source-verified secondary synthesis of published abstracts and selected paper sections, not an independent implementation or benchmark reproduction.
