# Provenance -- Sequence length curriculum

## Scope

This note is original coverage of the technique id `sequence-length-curriculum`, which the `pretrain-index` edge graph cites 11 times; the mirror entry was re-included after local correction. It covers staged growth of the training sequence length: what a stage changes, the reported evidence, design knobs, and pitfalls.

Boundary with existing archive material, checked 2026-12-24: no `sequence-length-curriculum/` folder existed. The upstream entry with this id was excluded from the data mirror and later re-included after local correction; the correction is recorded in `../pretrain-index/data/PROVENANCE.md` and is not reproduced here as content. Positional-encoding methods are covered in `../rope-and-context-extension/`, the decay-phase schedule in `../wsd-schedule/`, and the data side in `../pretraining-data-mixing/`. This note covers the staged-length schedule itself and links those notes.

## Primary sources and exact pins

| Source | Pin | License |
|---|---|---|
| Meta AI, *The Llama 3 Herd of Models* | arXiv:2407.21783v3, published 2024-07-31, updated 2024-11-23 | arXiv non-exclusive distribution 1.0 |
| Shouyuan Chen, Sherman Wong, Liangjian Chen, Yuandong Tian, *Extending Context Window of Large Language Models via Positional Interpolation* | arXiv:2306.15595v2, published 2023-06-27, updated 2023-06-28 | CC BY 4.0 |
| Bowen Peng, Jeffrey Quesnelle, Honglu Fan, Enrico Shippole, *YaRN: Efficient Context Window Extension of Large Language Models* | arXiv:2309.00071v3, published 2023-08-31, updated 2026-02-06 | CC BY 4.0 |
| Yiran Ding et al., *LongRoPE: Extending LLM Context Window Beyond 2 Million Tokens* | arXiv:2402.13753v1, published 2024-02-21 | CC BY-NC-ND 4.0 |
| Ning Shang et al., *LongRoPE2: Near-Lossless LLM Context Window Scaling* | arXiv:2502.20082v1, published 2025-02-27 | CC BY-NC-ND 4.0 |
| DeepSeek-AI, *DeepSeek-V3 Technical Report* | arXiv:2412.19437v2, published 2024-12-27, updated 2025-02-18 | arXiv non-exclusive distribution 1.0 |
| Yao Fu, Rameswar Panda, Xinyao Niu, Xiang Yue, Hannaneh Hajishirzi, Yoon Kim, Hao Peng, *Data Engineering for Scaling Language Models to 128K Context* | arXiv:2402.10171v1, published 2024-02-15 | CC BY 4.0 |
| Tianyu Gao, Alexander Wettig, Howard Yen, Danqi Chen, *How to Train Long-Context Language Models (Effectively)* | arXiv:2410.02660v4, published 2024-10-03, updated 2025-12-03 | arXiv non-exclusive distribution 1.0 |
| Xiaoran Liu, Hang Yan, Shuo Zhang, Chenxin An, Xipeng Qiu, Dahua Lin, *Scaling Laws of RoPE-based Extrapolation* | arXiv:2310.05209v2, published 2023-10-08, updated 2024-03-13 | arXiv non-exclusive distribution 1.0 |

## Verification performed

- Queried the arXiv API for each identifier and confirmed title, author list, version, publication date, update date, and comment field.
- Read the arXiv abstract pages to record the displayed license for each source.
- Read the abstracts for the reported results quoted in the README.
- Read the Llama 3 HTML text to confirm the six-stage 8K-to-128K context growth for the 405B model, the approximately 800B long-context tokens, the stated reason for deferring long-sequence training (quadratic attention compute), and the success criteria (recovery of short-context evaluations and needle-in-a-haystack solving up to the new length).
- Read the DeepSeek-V3 HTML text to confirm the two YaRN phases of 1,000 steps each from 4K to 32K to 128K.
- Read the LongRoPE abstract to confirm the progressive strategy (fine-tune to 256K, then a second positional interpolation to 2,048K) and the 8K re-adjustment.
- Did not run training or evaluation code; did not inspect upstream repositories or verify any third-party code license.

## Reproducibility and verification limits

- No result was independently reproduced. Every quantitative claim is author-reported at the cited version and scale.
- The cited studies start from different base models (LLaMA2, LLaMA3, Mistral, DeepSeek-V3), use different extension methods, and evaluate with different protocols; their stage budgets and percentages are not directly comparable.
- The Llama 3 staged-length result is reported for the 405B model; the small-scale extension results (LLaMA2 7B to 13B, LLaMA3-8B) do not establish that the same stage budget transfers across scales.
- The ProLong finding that training beyond the evaluation length helps is reported at 8B scale on one continued-training recipe and is not established as a general rule.
- The note states that the curriculum's benefit over training at the final length from the start is not measured head-to-head in the cited sources; that is a gap in the cited literature as read here, not a claim of no benefit.
- LongRoPE and LongRoPE2 are under CC BY-NC-ND 4.0; they are cited and paraphrased with attribution only, with no text or figure reproduced. Llama 3, DeepSeek-V3, ProLong, and the RoPE scaling-law paper are under the arXiv non-exclusive distribution license; no text is reproduced from them.
- No paper text, figures, tables, code, datasets, weights, checkpoints, or artifacts are vendored.

## Contribution rights and reuse

- **Maintainer authorization (2026-12-24):** the maintainer asked for notes on the most-cited unmirrored technique ids in the archive's concept graph, starting with the top cluster. This original note and its metadata are authorized for contribution under **MIT + NO CLAUDE License (MITNC-1.0)**.
- **Scope:** original prose, one summary table, links, and commentary only. No upstream code, datasets, figures, weights, checkpoints, logs, PDFs, or benchmark/canary tasks are vendored.
- **Upstream rights:** the cited papers remain under their own licenses listed above; they are cited and paraphrased with attribution only.
- **Attribution:** preserve the arXiv identifier, version, authors, title, publication date, and license for each cited source in this file and in the README references.
- **Verification boundary:** source-verified secondary synthesis of published abstracts and selected paper sections, not an independent implementation or benchmark reproduction.
