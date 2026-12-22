# Provenance — DiLoCo systems and resilience

## Scope

This note covers the systems/resilience side of the DiLoCo family: streaming/fragmented synchronization, overlap and delay compensation, asynchronous and decoupled learners, gossip and no-collective methods, heterogeneous/non-IID correction, MoE routing under infrequent sync, sync scheduling on shared infrastructure, and downstream drift in the nanochat pipeline. Core DiLoCo algorithms, scaling laws, inner-optimizer choices, and compression are in `../diloco-family/`; merging-inspired aggregation is in `../merging-distributed-aggregation/`; broader decentralized/federated pretraining is in `../decentralized-federated-pretraining/`.

## Primary sources and exact pins

All arXiv HTML versions below were retrieved on **2026-12-22**. License labels are those displayed by the retrieved arXiv pages and are recorded as declared terms, not as a rights clearance.

| Topic | Source | Pin and license |
| --- | --- | --- |
| Streaming DiLoCo | Arthur Douillard et al., *Streaming DiLoCo with overlapping communication: Towards a Distributed Free Lunch* | [arXiv:2501.18512v1](https://arxiv.org/abs/2501.18512v1), v1 submitted 2025-01-30. **CC BY 4.0**. |
| CoCoDC delay compensation | Ying Zhu, Yang Xu, Hongli Xu, Yunming Liao, Zhiwei Yao, Liusheng Huang, *Cross-region Model Training with Communication-Computation Overlapping and Delay Compensation* | [arXiv:2504.17672v1](https://arxiv.org/abs/2504.17672v1), v1 submitted 2025-04-24. **arXiv.org perpetual non-exclusive license**. |
| Decoupled Momentum | Sasho Nedelkoski, Alexander Acker, Odej Kao, Soeren Becker, Dominik Scheinert, *Distributed Low-Communication Training with Decoupled Momentum Optimization* | [arXiv:2510.03371v1](https://arxiv.org/abs/2510.03371v1), v1 submitted 2025-10-03. **CC BY 4.0**. |
| DiLoCoX | Ji Qi, WenPeng Zhu, Li Li, Ming Wu, et al., *DiLoCoX: A Low-Communication Large-Scale Training Framework for Decentralized Cluster* | [arXiv:2506.21263v1](https://arxiv.org/abs/2506.21263v1), v1 submitted 2025-06-26. **CC BY 4.0**. |
| NoLoCo | Jari Kolehmainen, Nikolay Blagoev, Semih Kara, John Donaghy, et al., *NoLoCo: No-all-reduce Low Communication Training Method for Large Models* | [arXiv:2506.10911v2](https://arxiv.org/abs/2506.10911v2), v1 submitted 2025-06-12. **CC BY 4.0**. |
| GASLoC | Pietro Cagnasso, Eugene Belilovsky, Edouard Oyallon, *Unifying Local Communications and Local Updates for LLM Pretraining* | [arXiv:2606.11081v1](https://arxiv.org/abs/2606.11081v1), v1 submitted 2026-06-09. **CC BY 4.0**. |
| HeLoCo | Abdullah Al Asif, Patrick Diem, Juan Pablo Muñoz, Felix Wolf, et al., *HeLoCo: Efficient asynchronous low-communication training under data and device heterogeneity* | [arXiv:2606.00271v1](https://arxiv.org/abs/2606.00271v1), v1 submitted 2026-05-29. **CC BY 4.0**. |
| Decoupled DiLoCo | Arthur Douillard, Keith Rush, Yani Donchev, Zachary Charles, et al., *Decoupled DiLoCo for Resilient Distributed Pre-training* | [arXiv:2604.21428v1](https://arxiv.org/abs/2604.21428v1), v1 submitted 2026-04-23. **CC BY 4.0**. |
| Factored Gossip DiLoCo | Chamin Hewa Koneputugodage, Thalaiyasingam Ajanthan, Sameera Ramasinghe, Hadi Mohaghegh Dolatabadi, et al., *Factored Gossip DiLoCo: Reducing Blocking Communication in DiLoCo* | [arXiv:2606.22768v1](https://arxiv.org/abs/2606.22768v1), v1 submitted 2026-06-22. **CC BY 4.0**. |
| MoE DiLoCo routing stability | Esther Xin, *Distributed MoE Pretraining with DiLoCo: Routing Stability Under Infrequent Synchronization* | [arXiv:2612.01273v1](https://arxiv.org/abs/2612.01273v1), v1 submitted 2026-12-01. **arXiv.org perpetual non-exclusive license**. |
| DiLoCo scheduling on shared infrastructure | Maxwell Twelftree, David Lemphers, An-chi He, Yue Yang, et al., *Not Every Sync Is Safe: Calibrated DiLoCo Scheduling for Shared AI Infrastructure* | [arXiv:2607.02544v1](https://arxiv.org/abs/2607.02544v1), v1 submitted 2026-06-24. **CC BY 4.0**. |
| nanochat + DiLoCo | Alexander Acker, Soeren Becker, Sasho Nedelkoski, Dominik Scheinert, et al., *What happens when nanochat meets DiLoCo?* | [arXiv:2511.13761v1](https://arxiv.org/abs/2511.13761v1), v1 submitted 2025-11-14. **CC BY 4.0**. |

## Verification performed

- Retrieved arXiv abstract pages and HTML full texts for the pinned versions; inspected the algorithm definitions, system architecture, main results, simulations, and limitations where present.
- Checked the displayed license text on each retrieved page.
- Did **not** run distributed training, communication, or serving experiments. Did **not** download or vendor model weights, checkpoints, datasets, figures, or logs.
- Numerical values are transcribed from the authors' reported text/tables. Decoupled DiLoCo's million-chip goodput/uptime results are explicitly labeled as modeled simulations; the note says so.

## Reproducibility and verification limits

- Results are **author-reported** and not independently replicated. Scale is uneven: the MoE routing study is 78M; several systems papers use small-to-billion-parameter models; DiLoCoX reports a 107B model over 1 Gbps; Decoupled DiLoCo's largest chip-count availability table is a model, not a physical deployment.
- Decoupled DiLoCo's simulation assumes a per-chip mean time between interruptions and scales the real batch size proportionally; the modeled uptime/goodput numbers should not be read as measured results at that chip count.
- GASLoC's convergence theory is in the homogeneous setting; heterogeneous-bandwidth gains are empirical. NoLoCo's convergence analysis depends on its Nesterov/subgroup variant; practical behavior may depend on subgroup selection.
- HeLoCo and scheduling percentages are specific to their multilingual/non-IID and vLLM sidecar setups.
- The nanochat downstream gap is one small pipeline and one model; it is a caution about representation drift, not a general claim that low-communication pretraining always harms post-training.
- Communication metrics differ across papers (peak vs total bandwidth, fragment schedules, compression, modeling assumptions). Compare baselines and accounting.
- No upstream code, data, weights, checkpoints, or logs are vendored. Licenses vary as listed above.

## Contribution rights and reuse

- **Maintainer authorization (2026-12-22):** the maintainer requested deep research and archive PRs on DiLoCo and distributed training, including systems/resilience topics, and authorized original notes with exact pins and caveats. This original note and its metadata are authorized for contribution under **MIT + NO CLAUDE License (MITNC-1.0)**.
- **Scope:** original prose, tables, links, and commentary only. No upstream code, datasets, figures, weights, checkpoints, logs, PDFs, or benchmark/canary tasks are vendored.
- **Upstream rights:** each paper remains under its own declared license. The note copies no paper text; arXiv non-exclusive papers are cited and linked only. Linked code/models remain under their own terms and are not relicensed here.
- **Attribution:** preserve the arXiv identifiers, versions, titles, authors, URLs, and license labels in this file. Do not copy paper text, tables, figures, code, or checkpoints without an applicable license or permission.
- **Verification boundary:** source-verified secondary synthesis, not an independent implementation or benchmark reproduction.
