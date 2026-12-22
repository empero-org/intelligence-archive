# Provenance — Weight-averaging mechanisms

## Scope

This note synthesizes mechanisms and failure modes behind weight averaging and checkpoint merging: local quadratic variance reduction, rank-1 trajectory geometry, reconstruction limits, lag–noise decomposition, schedule–estimator interaction, estimator-aware training, and counterevidence. Method and schedule details are in `../pretraining-checkpoint-merging/` and `../merging-pretraining-runs/`.

## Primary sources and exact pins

All arXiv HTML versions below were retrieved on **2026-12-22**. License labels are those displayed by the retrieved arXiv pages and are recorded as declared terms, not as a rights clearance.

| Topic | Source | Pin and license |
| --- | --- | --- |
| Local quadratic theory for checkpoint averaging | Yunshui Li et al., *Model Merging in Pre-training of Large Language Models* | [arXiv:2505.12082v3](https://arxiv.org/abs/2505.12082v3), v1 submitted 2025-05-17. **CC BY 4.0**. |
| Cross-mixture variance decomposition | Bing Liu et al., *Mix Merge: Improving LLM Pre-Training by Merging Across Data Mixtures* | [arXiv:2612.34421v1](https://arxiv.org/abs/2612.34421v1), v1 submitted 2026-12-21. **arXiv.org perpetual non-exclusive license**. |
| Hierarchical trajectory variance analysis | Zhehao Huang et al., *Trajectory Soup: Pushing the Compute-Scaling Frontier of LLM Mid-training via Diverse Trajectories* | [arXiv:2609.37169v1](https://arxiv.org/abs/2609.37169v1), v1 submitted 2026-09-29. **arXiv.org perpetual non-exclusive license**. |
| Rank-1 subspace and river-valley geometry | Wenjie Zhou et al., *Extra-Merge: Tracing the Rank-1 Subspace of Model Merging in Language Model Pre-Training* | [arXiv:2605.26484v1](https://arxiv.org/abs/2605.26484v1), v1 submitted 2026-05-26. **CC BY 4.0**. |
| Reconstruction limits and sequential consistency | Shihao Wang et al., *QAM: Quadratic-Accurate Checkpoint Merging via Sequential Consistency* | [arXiv:2609.35168v1](https://arxiv.org/abs/2609.35168v1), v1 submitted 2026-09-28. **CC BY 4.0**. |
| Lag–noise trade-off and LNWA for PTQ | Hanzhang Wang et al., *Understanding the Weight Averaging Mechanism in LLM Training for Post-Training Quantization* | [arXiv:2610.05329v1](https://arxiv.org/abs/2610.05329v1), v1 submitted 2026-10-04. **CC BY 4.0**. Code link in paper: <https://github.com/MOFA-LAB/weight-averaging-for-ptq> (not inspected for license in this note). |
| Terminal shrinkage and schedule–estimator interaction | Adam Ousherovitch, Yixin Wang, *Terminal Shrinkage Averaging Reveals a Schedule-Estimator Interaction in LLM Pretraining* | [arXiv:2609.25482v1](https://arxiv.org/abs/2609.25482v1), v1 submitted 2026-09-21. **CC BY 4.0**. |
| Training for the returned EMA (PACE) | Kwok Chun Au, Adam Block, *Training for the Model You Return: Improving Optimization for Iterate-Averaged Language Models* | [arXiv:2606.25086v2](https://arxiv.org/abs/2606.25086v2), v1 submitted 2026-06-23. **CC BY 4.0**. |
| Exclusive-knowledge retention (fine-tune regime) | Jinyu Tian, *Weight Averaging Silently Drops Exclusive Knowledge: Retention and Allocation in Language Model Merging* | [arXiv:2612.30467v1](https://arxiv.org/abs/2612.30467v1), v1 submitted 2026-12-18. **arXiv.org perpetual non-exclusive license**. |
| Expert training duration (fine-tune regime) | Nikita Kozodoi, Zainab Afolabi, Jack Butler, *Are we Merging the Right Models? Impact of Expert Training Duration on Model Merging for LLMs* | [arXiv:2607.11997v2](https://arxiv.org/abs/2607.11997v2), v1 submitted 2026-07-13. **arXiv.org perpetual non-exclusive license**. |
| Averaging vs LR schedules | Niccolò Ajroldi, Antonio Orvieto, Jonas Geiping, *When, Where and Why to Average Weights?* | [arXiv:2502.06761v3](https://arxiv.org/abs/2502.06761v3), v1 submitted 2025-02-10. **CC BY 4.0**. |
| WSM | Changxin Tian et al., *WSM: Decay-Free Learning Rate Schedule via Checkpoint Merging for LLM Pre-training* | [arXiv:2507.17634v2](https://arxiv.org/abs/2507.17634v2), v1 submitted 2025-07-23. **arXiv.org perpetual non-exclusive license**. |
| Anytime Pretraining | Alexandru Meterez et al., *Anytime Pretraining: Horizon-Free Learning-Rate Schedules with Weight Averaging* | [arXiv:2602.03702v2](https://arxiv.org/abs/2602.03702v2), v1 submitted 2026-02-03. **CC BY 4.0**. |
| Bayesian-optimized checkpoint merging | Deyuan Liu et al., *Checkpoint Merging via Bayesian Optimization in LLM Pretraining* | [arXiv:2403.19390v2](https://arxiv.org/abs/2403.19390v2), v1 submitted 2024-03-28. **CC BY 4.0**. |

## Verification performed

- Retrieved arXiv abstract pages and HTML full texts for the pinned versions; inspected the theoretical sections, main equations, result tables, and stated limitations where present.
- Checked the displayed license text on each retrieved page. The arXiv non-exclusive and CC BY 4.0 labels above come from arXiv, not from third-party summaries.
- Did **not** run training, merging, evaluation, quantization, or optimization experiments. Did **not** download or vendor model weights, checkpoints, datasets, figures, or result logs.
- Numerical values are transcribed from the authors' reported tables or text. Where a result is preliminary or restricted to a specific setup, that qualification is carried into the note.

## Reproducibility and verification limits

- The mechanisms are supported by **author-reported** experiments and local models (linear/quadratic regression, controlled NanoChat runs, 125M–1.3B models, Pythia/LLaMA up to 2B–12B). The theoretical results carry assumptions (local quadratic loss, positive-definite Hessian, convex or strongly convex classes, specific transition models) that are not guaranteed in frontier pretraining.
- QAM's reconstruction guarantee concerns endpoint error under a common local transition model, not downstream accuracy. Its empirical evaluation on sparse Adam histories is explicitly a heuristic, and the paper reports mixed short-window results and a matched-moment diagnostic showing second-order consistency does not determine downstream performance.
- TSA's depth-22 result is preliminary: only one of three seeds individually exceeded the CORE threshold, and the paper says so. Extra-Merge requires validation-loss line search; its reported downstream gain (+0.59 average on Pythia-12B) is small and from one model family.
- PTQ results are on 125M–1.3B models; quantization precision and kernel rankings may differ at larger scale or different quantization schemes.
- The exclusive-knowledge and expert-duration results are **fine-tune merging**, not pretraining-checkpoint averaging. They are included only as labeled boundary evidence.
- Selection over validation data is used in several methods; reported gains can be optimistic unless the test set is separate.
- No upstream code, data, weights, checkpoints, figures, or logs are vendored. Code links are for provenance only and were not executed or license-audited.

## Contribution rights and reuse

- **Maintainer authorization (2026-12-22):** the maintainer requested deep research and archive PRs on checkpoint merging during pretraining, including mechanisms and failure modes, and authorized original notes with exact source pins and caveats. This original note and its metadata are authorized for contribution under **MIT + NO CLAUDE License (MITNC-1.0)**.
- **Scope:** original prose, equations restated in the note's own notation, links, and commentary only. No upstream code, datasets, figures, weights, checkpoints, logs, PDFs, or benchmark/canary tasks are vendored.
- **Upstream rights:** each paper remains under its own declared license as listed above. CC BY 4.0 papers permit reuse with attribution, but this note copies no paper text; arXiv non-exclusive papers are cited and linked only. Linked code and models remain under their own terms and are not relicensed here.
- **Attribution:** preserve the arXiv identifiers, versions, titles, authors, URLs, and license labels in this file. Do not copy paper text, tables, figures, or code without an applicable license or permission.
- **Verification boundary:** source-verified secondary synthesis, not an independent implementation or benchmark reproduction.
