# Provenance — Decentralized and federated pretraining

## Scope

This note covers internet-scale and decentralized/federated pretraining and adaptation systems: INTELLECT-1, Covenant-72B, Go With The Flow, SPICE, FlexOlmo, FoMoE, heterogeneous low-bandwidth pipeline+SparseLoCo, and FedSubMuon. The core DiLoCo optimizer family is covered by `../diloco-family/`; systems/resilience by `../diloco-systems/`; merging-inspired and federated merging methods by `../merging-distributed-aggregation/`; local-SGD theory by `../local-sgd-theory/`.

## Primary sources and exact pins

All arXiv HTML versions below were retrieved on **2026-12-22**. License labels are those displayed by the retrieved arXiv pages and are recorded as declared terms, not as a rights clearance.

| Topic | Source | Pin and license |
| --- | --- | --- |
| INTELLECT-1 | Sami Jaghouar, Jack Min Ong, Manveer Basra, Fares Obeid, et al., *INTELLECT-1 Technical Report* | [arXiv:2412.01152v1](https://arxiv.org/abs/2412.01152v1), v1 submitted 2024-12-02. **CC BY 4.0**. |
| Covenant-72B | Joel Lidin, Amir Sarfi, Erfan Miahi, Quentin Anthony, et al., *Covenant-72B: Pre-Training a 72B LLM with Trustless Peers Over-the-Internet* | [arXiv:2603.08163v2](https://arxiv.org/abs/2603.08163v2), v1 submitted 2026-03-09. **CC BY 4.0**. |
| Go With The Flow | Nikolay Blagoev, Bart Cox, Jérémie Decouchant, Lydia Y. Chen, *Go With The Flow: Churn-Tolerant Decentralized Training of Large Language Models* | [arXiv:2509.21221v1](https://arxiv.org/abs/2509.21221v1), v1 submitted 2025-09-25. **CC BY 4.0**. |
| SPICE | Pietro Cagnasso, Daniele Kopyshevskiy, Edouard Oyallon, Eugene Belilovsky, *SPICE: Sparse Parameter Gossip for LLM Pretraining* | [arXiv:2611.23053v1](https://arxiv.org/abs/2611.23053v1), v1 submitted 2026-11-17. **CC BY 4.0**. |
| FlexOlmo | Weijia Shi, Akshita Bhagia, Kevin Farhat, Niklas Muennighoff, et al., *FlexOlmo: Open Language Models for Flexible Data Use* | [arXiv:2507.07024v4](https://arxiv.org/abs/2507.07024v4), v1 submitted 2025-07-09. **CC BY 4.0**. Code/model links in paper (AllenAI); not license-audited here. |
| FoMoE | Lorenzo Sani, Zeyu Cao, Meghdad Kurmanji, Alex Iacob, et al., *FoMoE: Breaking the Full-Replica Barrier with a Federation of MoEs* | [arXiv:2606.19025v2](https://arxiv.org/abs/2606.19025v2), v1 submitted 2026-06-17. **arXiv.org perpetual non-exclusive license**. |
| Heterogeneous low-bandwidth pipeline + SparseLoCo | Yazan Obeidi, Amir Sarfi, Joel Lidin, Paul Janson, et al., *Heterogeneous Low-Bandwidth Pre-Training of LLMs* | [arXiv:2601.02360v1](https://arxiv.org/abs/2601.02360v1), v1 submitted 2026-01-05. **CC BY 4.0**. |
| FedSubMuon | Shaolong Chen, Youming Tao, Shuzhen Chen, Falko Dressler, Qingqing Ye, Di Wang, *FedSubMuon: Communication-Efficient Federated LLM Fine-Tuning via Structured Subspace Muon* | [arXiv:2609.06073v1](https://arxiv.org/abs/2609.06073v1), v1 submitted 2026-09-05. **CC BY 4.0**. |

Cross-referenced in the note but documented in `../merging-distributed-aggregation/`: IsoLoCo (`2607.03011v1`, CC BY 4.0), FedFiOT (`2611.06783v1`, CC BY-NC-SA 4.0), Potara (`2602.18658v2`, CC BY 4.0).

## Verification performed

- Retrieved arXiv abstract pages and HTML full texts for the pinned versions; inspected system descriptions, main result claims, scale details, and stated limitations where present.
- Checked the displayed license text on each retrieved page.
- Did **not** run distributed/federated training, churn tests, or bandwidth benchmarks. Did **not** download or vendor model weights, checkpoints, datasets, figures, or logs.
- Numerical values are transcribed from the authors' reported text/tables. Where a number is a projection or model (e.g., FoMoE's 100B projection), the note labels it.

## Reproducibility and verification limits

- All results are **author-reported** and not independently replicated. Technical reports and system papers use their own baselines, hardware, data, and evaluation suites.
- Scale is uneven: INTELLECT-1 is 10B/1T, Covenant-72B is 72B/1.1T, SPICE is 134M, FlexOlmo is up to 37B/20B-active, FoMoE's 100B numbers are system projections, GWTF evaluates GPT-like/LLaMA-like models, and FedSubMuon is a federated fine-tuning result on Llama-1B/Qwen-4B.
- Communication-reduction percentages use different baselines (data parallel, DDP, DiLoCo, dense gossip). They are not directly comparable without the baseline and accounting.
- Churn/fault-tolerance studies rely on assumptions about failure distributions, node availability, and bandwidth. For example, GWTF runs on a 5×A4000 private cluster with logical nodes and emulates 10 locations, bandwidth limits, latency, and churn rather than using a real wide-area testbed. Real deployments may differ.
- Data-sovereign MoE systems change architecture and inference behavior; legal/licensing effects of data opt-out are separate from the technical mechanism and were not audited.
- No upstream code, data, weights, checkpoints, or logs are vendored. Code/model links in papers are for provenance only and were not executed or license-audited.

## Contribution rights and reuse

- **Maintainer authorization (2026-12-22):** the maintainer requested deep research and archive PRs on distributed training and decentralized/federated pretraining, and authorized original notes with exact pins and caveats. This original note and its metadata are authorized for contribution under **MIT + NO CLAUDE License (MITNC-1.0)**.
- **Scope:** original prose, tables, links, and commentary only. No upstream code, datasets, figures, weights, checkpoints, logs, PDFs, or benchmark/canary tasks are vendored.
- **Upstream rights:** each paper remains under its own declared license as listed above. The note copies no paper text; arXiv non-exclusive papers are cited and linked only. Linked code/models remain under their own terms and are not relicensed here.
- **Attribution:** preserve the arXiv identifiers, versions, titles, authors, URLs, and license labels in this file. Do not copy paper text, tables, figures, code, or checkpoints without an applicable license or permission.
- **Verification boundary:** source-verified secondary synthesis, not an independent implementation or benchmark reproduction.
