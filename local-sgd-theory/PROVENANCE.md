# Provenance — Local SGD and federated-averaging theory

## Scope

This note covers optimization theory and optimizer analysis relevant to low-communication distributed training: Local SGD/FedAvg time complexity, outer learning rates/momentum/acceleration, heterogeneous-horizon local SGD, sparse/overlapped communication, and adaptive+compressed decentralized training. DiLoCo-family algorithms and systems are in `../diloco-family/` and `../diloco-systems/`; merging-inspired aggregation is in `../merging-distributed-aggregation/`.

## Primary sources and exact pins

All arXiv HTML versions below were retrieved on **2026-12-22**. License labels are those displayed by the retrieved arXiv pages and are recorded as declared terms, not as a rights clearance.

| Topic | Source | Pin and license |
| --- | --- | --- |
| Local SGD and FedAvg through time complexity | Adrien Fradin, Peter Richtárik, Alexander Tyurin, *Local SGD and Federated Averaging Through the Lens of Time Complexity* | [arXiv:2509.23207v1](https://arxiv.org/abs/2509.23207v1), v1 submitted 2025-09-27. **arXiv.org perpetual non-exclusive license**. |
| Outer optimizers in Local SGD | Ahmed Khaled, Satyen Kale, Arthur Douillard, Chi Jin, et al., *Understanding Outer Optimizers in Local SGD: Learning Rates, Momentum, and Acceleration* | [arXiv:2509.10439v3](https://arxiv.org/abs/2509.10439v3), v1 submitted 2025-09-12. **arXiv.org perpetual non-exclusive license**. |
| Heterogeneous-Horizon Exact-Weight Local SGD | Dmitry Pasechnyuk-Vilensky, Martin Takáč, *Heterogeneous-Horizon Exact-Weight Local SGD* | [arXiv:2604.24463v2](https://arxiv.org/abs/2604.24463v2), v1 submitted 2026-04-27. **CC BY 4.0**. |
| LOSCAR-SGD | Yassine Maziane, Ammar Mahran, Artavazd Maranjyan, Peter Richtárik, *LOSCAR-SGD: Local SGD with Communication-Computation Overlap and Delay-Corrected Sparse Model Averaging* | [arXiv:2605.20866v1](https://arxiv.org/abs/2605.20866v1), v1 submitted 2026-05-20. **CC BY 4.0**. |
| LoDAdaC | Wei Liu, Anweshit Panda, Ujwal Pandey, Haven Cook, et al., *LoDAdaC: a unified local training-based decentralized framework with adaptive gradients and compressed communication* | [arXiv:2604.09970v1](https://arxiv.org/abs/2604.09970v1), v1 submitted 2026-04-11. **arXiv.org perpetual non-exclusive license**. |
| SNOO (related optimizer result) | Dominik Kallusky, Vinay Rao, Vishal Nandavanam, Hao-Jun Michael Shi, *SNOO: Step-K Nesterov Outer Optimizer - The Surprising Effectiveness of Nesterov Momentum Applied to Pseudo-Gradients* | [arXiv:2510.15830v1](https://arxiv.org/abs/2510.15830v1), v1 submitted 2025-10-17. **arXiv.org perpetual non-exclusive license**. |
| GPA (related optimizer result) | Aaron Defazio, Konstantin Mishchenko, Parameswaran Raman, Hao-Jun Michael Shi, et al., *Smoothing DiLoCo with Primal Averaging for Faster Training of LLMs* | [arXiv:2512.17131v3](https://arxiv.org/abs/2512.17131v3), v1 submitted 2025-12-18. **CC BY 4.0**. |

Cross-referenced in the note but documented elsewhere: single global merging (`2507.06542v4`, CC BY 4.0) in `../merging-distributed-aggregation/`; cross-run data-mixture and trajectory merging in `../merging-pretraining-runs/`.

## Verification performed

- Retrieved arXiv abstract pages and HTML full texts for the pinned versions; inspected problem setups, assumptions, main theorems/contributions, experiments (where present), and limitations.
- Checked the displayed license text on each retrieved page.
- Did **not** implement or run any of the theoretical algorithms, proofs, or experiments. Did **not** download or vendor model weights, checkpoints, datasets, figures, or logs.
- Claims in the note are paraphrases of the authors' stated contributions and limitations; no theorem is presented as verified by this archive.

## Reproducibility and verification limits

- These are theory papers with assumptions (smoothness, unbiased gradients, bounded variance, convexity/PL conditions, homogeneous data, etc.) that are not guaranteed in frontier LLM pretraining. Some include small/medium-scale experiments; none is a frontier-scale validation.
- The Local SGD time-complexity paper's negative result is about canonical Local SGD under a specific computation/communication time model; the constructive Dual/Decaying Local SGD proposals are theoretical and up to logarithmic factors.
- The outer-optimizer analysis is for Generalized Local SGD; applying it directly to DiLoCo with AdamW/Muon inner optimizers and outer momentum is heuristic unless the assumptions hold.
- HEW-Local SGD is convex finite-sum theory; its local-control baseline is conservative and the general heterogeneous theory is less sharp than the structured comparison regimes.
- LOSCAR-SGD is data-homogeneous and smooth non-convex; LoDAdaC's convergence theory assumes smoothness, lower-boundedness, a doubly stochastic mixing matrix, almost-surely bounded gradients (stronger than bounded variance), and a contractive-error compressor, and its experiments are image classification and small GPT-style models.
- SNOO and GPA are author-reported optimizer results covered in more detail in `../diloco-family/`; this note includes them only as related optimizer evidence.
- No upstream code, data, weights, checkpoints, or logs are vendored. Licenses vary as listed above.

## Contribution rights and reuse

- **Maintainer authorization (2026-12-22):** the maintainer requested deep research and archive PRs on distributed training and local-SGD theory, and authorized original notes with exact pins and caveats. This original note and its metadata are authorized for contribution under **MIT + NO CLAUDE License (MITNC-1.0)**.
- **Scope:** original prose, tables, links, and commentary only. No upstream code, datasets, figures, weights, checkpoints, logs, PDFs, or benchmark/canary tasks are vendored.
- **Upstream rights:** each paper remains under its own declared license as listed above. The note copies no paper text; arXiv non-exclusive papers are cited and linked only. Linked code/models remain under their own terms and are not relicensed here.
- **Attribution:** preserve the arXiv identifiers, versions, titles, authors, URLs, and license labels in this file. Do not copy paper text, tables, figures, code, or checkpoints without an applicable license or permission.
- **Verification boundary:** source-verified secondary synthesis, not an independent proof check or benchmark reproduction.
