# Provenance — Merging-inspired distributed aggregation

## Scope

This note covers the use of model-merging methods inside distributed and federated training: merging-inspired outer aggregation in DiLoCo (IsoLoCo/Iso-C), single global merging in decentralized learning, and federated merging/personalization methods (FedFiOT, Potara). The DiLoCo optimizer family is covered in `../diloco-family/` and systems/resilience in `../diloco-systems/`; larger decentralized/federated pretraining systems are in `../decentralized-federated-pretraining/`.

## Primary sources and exact pins

All arXiv HTML versions below were retrieved on **2026-12-22**. License labels are those displayed by the retrieved arXiv pages and are recorded as declared terms, not as a rights clearance.

| Topic | Source | Pin and license |
| --- | --- | --- |
| DiLoCo (background) | Arthur Douillard et al., *DiLoCo: Distributed Low-Communication Training of Language Models* | [arXiv:2311.08105v3](https://arxiv.org/abs/2311.08105v3), v1 submitted 2023-11-14. **arXiv.org perpetual non-exclusive license**. |
| Merging-inspired aggregation in DiLoCo (IsoLoCo) | Stefan Horoi, Benjamin Thérien, Guy Wolf, Eugene Belilovsky, *Can Model Merging Improve Aggregation in DiLoCo?* | [arXiv:2607.03011v1](https://arxiv.org/abs/2607.03011v1), v1 submitted 2026-07-03. **CC BY 4.0**. |
| Iso-C / isotropic merging | Daniel Marczak, Simone Magistri, Sebastian Cygert, Bartłomiej Twardowski, Andrew D. Bagdanov, Joost van de Weijer, *No Task Left Behind: Isotropic Model Merging with Common and Task-Specific Subspaces* | [arXiv:2502.04959v3](https://arxiv.org/abs/2502.04959v3), v1 submitted 2025-02-07. **CC BY 4.0**. Code: <https://github.com/danielm1405/iso-merging> (not inspected or executed). |
| Single global merging in decentralized learning | Tongtian Zhu et al., *On the Surprising Effectiveness of a Single Global Merging in Decentralized Learning* | [arXiv:2507.06542v4](https://arxiv.org/abs/2507.06542v4), v1 submitted 2025-07-09. **CC BY 4.0**. |
| FedFiOT | Quan Minh Nguyen, Hoang M. Ngo, Bhakti Chowkwale, Yasaman Keshtkarjahromi, My T. Thai, *FedFiOT: Fisher-Weighted Optimal Transport for Model Merging in One-Shot and Few-Round Federated Learning* | [arXiv:2611.06783v1](https://arxiv.org/abs/2611.06783v1), v1 submitted 2026-11-04. **CC BY-NC-SA 4.0**. |
| Potara (federated-local merging) | Yinan Zou, Md Kamran Chowdhury Shisher, Christopher G. Brinton, Vishrant Tripathi, *Communication-Efficient Personalized Adaptation via Federated-Local Model Merging* | [arXiv:2602.18658v2](https://arxiv.org/abs/2602.18658v2), v1 submitted 2026-02-20. **CC BY 4.0**. |

## Verification performed

- Retrieved arXiv abstract pages and HTML full texts for the pinned versions; inspected algorithm definitions, main tables, theoretical claims, and limitations where present.
- Checked the displayed license text on each retrieved page. FedFiOT's **CC BY-NC-SA 4.0** label is treated as a non-commercial/share-alike restriction on that paper; the note cites and links it only.
- Did **not** run distributed/federated training or merging experiments. Did **not** download or vendor model weights, checkpoints, datasets, figures, or logs.
- Numerical values are transcribed from the authors' reported tables/text. Setup details (model sizes, worker counts, datasets) are included where the paper provides them.

## Reproducibility and verification limits

- Results are **author-reported** and not independently replicated. IsoLoCo is evaluated only up to 1B dense Transformer language models, with no MoE/efficient-attention/hybrid architectures and no convergence proof for merging-based outer steps.
- The single-global-merging empirical results are vision tasks (Tiny ImageNet, CIFAR-100); some experiments use decentralized AdamW while the theory is on decentralized SGD. The paper says observations are consistent with decentralized SGD, but LLM-scale validation is absent.
- FedFiOT and Potara are federated-learning settings at vision/fine-tuning scale, not LLM pretraining. FedFiOT evaluates CIFAR-10, SVHN, and CINIC-10 image recognition with a small CNN and Dirichlet client partitions; Potara evaluates vision and language benchmarks. Their code was not audited or vendored here.
- Potara uses a linear-mode-connectivity/variance-trace bound; its closed-form weights depend on those assumptions and on the specific federated/local model pair.
- Communication budgets, model scales, data heterogeneity, and number of rounds differ across the cited papers. Percentage gains should not be compared across settings.
- No upstream code, data, weights, checkpoints, or logs are vendored. Code links are for provenance only and were not executed or license-audited.

## Contribution rights and reuse

- **Maintainer authorization (2026-12-22):** the maintainer requested deep research and archive PRs on model merging and distributed training, including merging-inspired aggregation, and authorized original notes with exact pins and caveats. This original note and its metadata are authorized for contribution under **MIT + NO CLAUDE License (MITNC-1.0)**.
- **Scope:** original prose, tables, links, and commentary only. No upstream code, datasets, figures, weights, checkpoints, logs, PDFs, or benchmark/canary tasks are vendored.
- **Upstream rights:** each paper remains under its own declared license as listed above. The note copies no paper text; arXiv non-exclusive and CC BY-NC-SA papers are cited and linked only. Linked code/models remain under their own terms and are not relicensed here.
- **Attribution:** preserve the arXiv identifiers, versions, titles, authors, URLs, and license labels in this file. Do not copy paper text, tables, figures, code, or checkpoints without an applicable license or permission.
- **Verification boundary:** source-verified secondary synthesis, not an independent implementation or benchmark reproduction.
