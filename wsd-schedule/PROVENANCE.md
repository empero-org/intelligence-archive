# Provenance -- Warmup-Stable-Decay (WSD) learning-rate schedule

## Scope

This note is original coverage of the technique id `wsd-schedule`, which the `pretrain-index` edge graph cites 16 times; the mirror entry was re-included after local correction. It covers the Warmup-Stable-Decay learning-rate schedule: the formula, the reported evidence, decay-phase design choices, branching and reuse, and pitfalls.

Boundary with existing archive material, checked 2026-12-24: no `wsd-schedule/` folder existed. Decay-free schedules, checkpoint merging, weight averaging, and anytime training are covered in `../pretraining-checkpoint-merging/` and `../weight-averaging-mechanisms/`; the data side of the decay phase is in the mirror entry `../pretrain-index/data/data-mixing-curriculum/mid-training-annealing-cooldown.md`. This note covers the schedule itself and links those notes instead of repeating their pins.

## Primary sources and exact pins

All arXiv items were retrieved on 2026-12-24 from the arXiv API and the abstract pages for the exact versions listed.

| Source | Pin | License |
|---|---|---|
| Shengding Hu et al., *MiniCPM: Unveiling the Potential of Small Language Models with Scalable Training Strategies* | arXiv:2404.06395v3, published 2024-04-09, updated 2024-06-03 | CC BY 4.0 |
| Alexander Hägele, Elie Bakouch, Atli Kosson, Loubna Ben Allal, Leandro Von Werra, Martin Jaggi, *Scaling Laws and Compute-Optimal Training Beyond Fixed Training Durations* | arXiv:2405.18392v3, published 2024-05-28, updated 2024-10-17; NeurIPS 2024 spotlight per the arXiv comment field | CC BY-SA 4.0 |
| Meta AI, *The Llama 3 Herd of Models* | arXiv:2407.21783v3, published 2024-07-31, updated 2024-11-23 | arXiv non-exclusive distribution 1.0 |
| DeepSeek-AI, *DeepSeek-V3 Technical Report* | arXiv:2412.19437v2, published 2024-12-27, updated 2025-02-18 | arXiv non-exclusive distribution 1.0 |
| Team OLMo et al., *2 OLMo 2 Furious* | arXiv:2501.00656v3, published 2024-12-31, updated 2025-10-08 | CC BY 4.0 |
| Alexandru Meterez, Pranav Ajit Nair, Depen Morwani, Cengiz Pehlevan, Sham Kakade, *Anytime Pretraining: Horizon-Free Learning-Rate Schedules with Weight Averaging* | arXiv:2602.03702v2, pins as recorded in `../pretraining-checkpoint-merging/PROVENANCE.md` | CC BY 4.0, as recorded there |

## Verification performed

- Queried the arXiv API for each identifier and confirmed title, author list, version, publication date, update date, and comment field.
- Read the arXiv abstract pages to record the displayed license for each source.
- Read the MiniCPM HTML text to confirm the WSD formula, the finding that about 10% of total tokens in decay is sufficient while 2.5% falls short, the reported loss drop in the decay phase, and the reuse of the pre-decay checkpoint for continued training.
- Read the Llama 3 HTML text to confirm that the learning rate is linearly annealed to 0 during annealing on the final 40M tokens at 128K context.
- Read the DeepSeek-V3 HTML text to confirm the schedule: linear warmup over 2K steps to 2.2e-4, constant until 10T tokens, cosine decay to 2.2e-5 over 4.3T tokens, then constant 2.2e-5 for 333B tokens and 7.3e-6 for the remaining 167B of the final 500B tokens.
- Read the OLMo 2 HTML text to confirm stage 1 warmup over 2,000 steps followed by cosine decay to 10% of peak, and the 5% to 10% FLOP mid-training stage that linearly decays the learning rate to zero.
- Did not run training or evaluation code; did not inspect upstream repositories or verify any third-party code license.

## Reproducibility and verification limits

- No result was independently reproduced. Every quantitative claim is author-reported at the cited version and scale.
- MiniCPM's schedule evidence is at small scale (0.036B to 2.4B) on its own data. Llama 3, DeepSeek-V3, and OLMo 2 are included as examples of published decay-phase configurations; they are not WSD runs and are not evidence for WSD.
- Hägele et al. study constant learning rates with cooldowns and stochastic weight averaging, which is adjacent to WSD but not the same recipe; the note keeps the two separate.
- Hägele et al. are under CC BY-SA 4.0. The note paraphrases and cites the work with attribution; no text is reproduced, so no share-alike obligation is triggered by this note.
- The statement that WSD enables cheaper scaling-law measurement is reported by MiniCPM and related to the reusable-run argument in Hägele et al.; this note does not verify the cost accounting.
- The Anytime Pretraining details are taken from the archive's `../pretraining-checkpoint-merging/` note and its provenance record rather than re-verified here.
- No paper text, figures, tables, code, datasets, weights, checkpoints, or artifacts are vendored.

## Contribution rights and reuse

- **Maintainer authorization (2026-12-24):** the maintainer asked for notes on the most-cited unmirrored technique ids in the archive's concept graph, starting with the top cluster. This original note and its metadata are authorized for contribution under **MIT + NO CLAUDE License (MITNC-1.0)**.
- **Scope:** original prose, one summary table, links, and commentary only. No upstream code, datasets, figures, weights, checkpoints, logs, PDFs, or benchmark/canary tasks are vendored.
- **Upstream rights:** the cited papers remain under their own licenses listed above; they are cited and paraphrased with attribution only.
- **Attribution:** preserve the arXiv identifier, version, authors, title, publication date, and license for each cited source in this file and in the README references.
- **Verification boundary:** source-verified secondary synthesis of published abstracts and selected paper sections, not an independent implementation or benchmark reproduction.
