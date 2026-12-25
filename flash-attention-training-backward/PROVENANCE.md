# Provenance -- FlashAttention and its training backward pass

## Scope

This note is original coverage of the technique id `flash-attention-training-backward`, which the `pretrain-index` edge graph cites 11 times; the mirror entry was re-included after local correction. It covers IO-aware exact attention and specifically the backward pass during training: what is saved, what is recomputed, how the family progressed, and implementation pitfalls.

Boundary with existing archive material, checked 2026-12-24: no `flash-attention-training-backward/` folder existed. The upstream entry with this id was excluded from the systems mirror and later re-included after local correction; the correction is recorded in `../pretrain-index/systems/PROVENANCE.md` and is not reproduced here as content. Fused-kernel and systems coverage lives in `../kernel-optimization/`, `../kernel-benchmarking/`, `../kernel-profiling-debugging/`, and the mirror entries linked from the README. This note covers the attention kernel family itself.

## Primary sources and exact pins

| Source | Pin | License |
|---|---|---|
| Tri Dao, Daniel Y. Fu, Stefano Ermon, Atri Rudra, Christopher Ré, *FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness* | arXiv:2205.14135v2, published 2022-05-27, updated 2022-06-23 | arXiv non-exclusive distribution 1.0 |
| Tri Dao, *FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning* | arXiv:2307.08691v1, published 2023-07-17 | arXiv non-exclusive distribution 1.0 |
| Jay Shah, Ganesh Bikshandi, Ying Zhang, Vijay Thakkar, Pradeep Ramani, Tri Dao, *FlashAttention-3: Fast and Accurate Attention with Asynchrony and Low-precision* | arXiv:2407.08608v2, published 2024-07-11, updated 2024-07-12 | CC BY 4.0 |

## Verification performed

- Queried the arXiv API for each identifier and confirmed title, author list, version, publication date, update date, and comment field.
- Read the arXiv abstract pages to record the displayed license for each source.
- Read the abstracts of all three papers for the reported numbers in the README.
- Read the FlashAttention HTML text to confirm the backward-pass description: the forward pass stores the output `O` and the softmax normalization statistics `(m, l)`, and the backward pass recomputes `S` and `P` from blocks of `Q`, `K`, and `V` instead of reading a stored attention matrix from HBM.
- Did not run, compile, profile, or benchmark any kernel; did not inspect upstream code repositories or verify any third-party code license.

## Reproducibility and verification limits

- No kernel was run or measured for this note. Every speedup, utilization, and accuracy number is author-reported from the cited version on the stated hardware (A100 for FlashAttention and FlashAttention-2, H100 for FlashAttention-3).
- The backward algorithm description is a summary of the published formulation; it does not cover every fused attention implementation, and libraries differ in what they save and in accumulation order.
- The implementation pitfalls (nondeterministic atomics, head-dimension coverage, additive bias support, mask parity between passes, FP32 accumulation, recomputation stacking with checkpointing) are general statements about fused attention kernels, not claims verified against a specific library version in this note.
- The FlashAttention and FlashAttention-2 papers are under the arXiv non-exclusive distribution license; they are cited and paraphrased with attribution only. FlashAttention-3 is CC BY 4.0.
- No paper text, figures, tables, code, datasets, weights, checkpoints, or artifacts are vendored.

## Contribution rights and reuse

- **Maintainer authorization (2026-12-24):** the maintainer asked for notes on the most-cited unmirrored technique ids in the archive's concept graph, starting with the top cluster. This original note and its metadata are authorized for contribution under **MIT + NO CLAUDE License (MITNC-1.0)**.
- **Scope:** original prose, one summary table, links, and commentary only. No upstream code, datasets, figures, weights, checkpoints, logs, PDFs, or benchmark/canary tasks are vendored.
- **Upstream rights:** the cited papers remain under their own licenses listed above; they are cited and paraphrased with attribution only.
- **Attribution:** preserve the arXiv identifier, version, authors, title, publication date, and license for each cited source in this file and in the README references.
- **Verification boundary:** source-verified secondary synthesis of published abstracts and selected paper sections, not an independent implementation or benchmark reproduction.
