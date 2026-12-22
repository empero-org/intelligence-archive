# Provenance — DiLoCo and the low-communication outer-optimizer family

## Scope

This note covers the DiLoCo algorithm, its scaling behavior, inner/outer optimizer changes, pseudo-gradient compression, and a summary of the wider low-communication variant family. Deeper dives on asynchronous/resilient and decentralized systems, merging-inspired aggregation, broader decentralized/federated pretraining, and local-SGD theory are in the companion notes `../diloco-systems/`, `../merging-distributed-aggregation/`, `../decentralized-federated-pretraining/`, and `../local-sgd-theory/`.

## Primary sources and exact pins

All arXiv HTML versions below were retrieved on **2026-12-22**. License labels are those displayed by the retrieved arXiv pages and are recorded as declared terms, not as a rights clearance.

| Topic | Source | Pin and license |
| --- | --- | --- |
| DiLoCo | Arthur Douillard, Qixuan Feng, Andrei A. Rusu, Rachita Chhaparia, Yani Donchev, Adhiguna Kuncoro, Marc'Aurelio Ranzato, Arthur Szlam, Jiajun Shen, *DiLoCo: Distributed Low-Communication Training of Language Models* | [arXiv:2311.08105v3](https://arxiv.org/abs/2311.08105v3), v1 submitted 2023-11-14. **arXiv.org perpetual non-exclusive license**. |
| Streaming DiLoCo | Arthur Douillard et al., *Streaming DiLoCo with overlapping communication: Towards a Distributed Free Lunch* | [arXiv:2501.18512v1](https://arxiv.org/abs/2501.18512v1), v1 submitted 2025-01-30. **CC BY 4.0**. |
| DiLoCo scaling laws | Zachary Charles, Gabriel Teston, Lucio Dery, Keith Rush, Nova Fallen, Zachary Garrett, Arthur Szlam, Arthur Douillard, *Communication-Efficient Language Model Training Scales Reliably and Robustly: Scaling Laws for DiLoCo* | [arXiv:2503.09799v1](https://arxiv.org/abs/2503.09799v1), v1 submitted 2025-03-12. **CC BY 4.0**. |
| MuLoCo | Benjamin Thérien, Xiaolong Huang, Aaron Defazio, Irina Rish, Eugene Belilovsky, *MuLoCo: Muon is a practical inner optimizer for DiLoCo* | [arXiv:2505.23725v3](https://arxiv.org/abs/2505.23725v3), v1 submitted 2025-05-29. **CC BY-NC-SA 4.0**. |
| SparseLoCo | Amir Sarfi, Benjamin Thérien, Joel Lidin, Eugene Belilovsky, *Overcoming the Communication-Performance Tradeoff in LLM Pretraining* (SparseLoCo) | [arXiv:2508.15706v3](https://arxiv.org/abs/2508.15706v3), v1 submitted 2025-08-21. **CC BY 4.0**. |
| IsoLoCo / merging-inspired aggregation | Stefan Horoi, Benjamin Thérien, Guy Wolf, Eugene Belilovsky, *Can Model Merging Improve Aggregation in DiLoCo?* | [arXiv:2607.03011v1](https://arxiv.org/abs/2607.03011v1), v1 submitted 2026-07-03. **CC BY 4.0**. |
| Iso-C (merging method used by IsoLoCo) | Daniel Marczak, Simone Magistri, Sebastian Cygert, Bartłomiej Twardowski, Andrew D. Bagdanov, Joost van de Weijer, *No Task Left Behind: Isotropic Model Merging with Common and Task-Specific Subspaces* | [arXiv:2502.04959v3](https://arxiv.org/abs/2502.04959v3), v1 submitted 2025-02-07. **CC BY 4.0**. Code: <https://github.com/danielm1405/iso-merging> (not inspected or executed). |
| DiLoCoX | Ji Qi, WenPeng Zhu, Li Li, Ming Wu, et al., *DiLoCoX: A Low-Communication Large-Scale Training Framework for Decentralized Cluster* | [arXiv:2506.21263v1](https://arxiv.org/abs/2506.21263v1), v1 submitted 2025-06-26. **CC BY 4.0**. |
| NoLoCo | Jari Kolehmainen, Nikolay Blagoev, Semih Kara, John Donaghy, et al., *NoLoCo: No-all-reduce Low Communication Training Method for Large Models* | [arXiv:2506.10911v2](https://arxiv.org/abs/2506.10911v2), v1 submitted 2025-06-12. **CC BY 4.0**. |
| Decoupled Momentum | Sasho Nedelkoski, Alexander Acker, Odej Kao, Soeren Becker, Dominik Scheinert, *Distributed Low-Communication Training with Decoupled Momentum Optimization* | [arXiv:2510.03371v1](https://arxiv.org/abs/2510.03371v1), v1 submitted 2025-10-03. **CC BY 4.0**. |
| Decoupled DiLoCo | Arthur Douillard, Keith Rush, Yani Donchev, Zachary Charles, et al., *Decoupled DiLoCo for Resilient Distributed Pre-training* | [arXiv:2604.21428v1](https://arxiv.org/abs/2604.21428v1), v1 submitted 2026-04-23. **CC BY 4.0**. |
| Factored Gossip DiLoCo | Chamin Hewa Koneputugodage, Thalaiyasingam Ajanthan, Sameera Ramasinghe, Hadi Mohaghegh Dolatabadi, et al., *Factored Gossip DiLoCo: Reducing Blocking Communication in DiLoCo* | [arXiv:2606.22768v1](https://arxiv.org/abs/2606.22768v1), v1 submitted 2026-06-22. **CC BY 4.0**. |
| GASLoC | Pietro Cagnasso, Eugene Belilovsky, Edouard Oyallon, *Unifying Local Communications and Local Updates for LLM Pretraining* | [arXiv:2606.11081v1](https://arxiv.org/abs/2606.11081v1), v1 submitted 2026-06-09. **CC BY 4.0**. |
| HeLoCo | Abdullah Al Asif, Patrick Diem, Juan Pablo Muñoz, Felix Wolf, et al., *HeLoCo: Efficient asynchronous low-communication training under data and device heterogeneity* | [arXiv:2606.00271v1](https://arxiv.org/abs/2606.00271v1), v1 submitted 2026-05-29. **CC BY 4.0**. |
| MoE DiLoCo routing stability | Esther Xin, *Distributed MoE Pretraining with DiLoCo: Routing Stability Under Infrequent Synchronization* | [arXiv:2612.01273v1](https://arxiv.org/abs/2612.01273v1), v1 submitted 2026-12-01. **arXiv.org perpetual non-exclusive license**. |
| DiLoCo scheduling on shared infrastructure | Maxwell Twelftree, David Lemphers, An-chi He, Yue Yang, et al., *Not Every Sync Is Safe: Calibrated DiLoCo Scheduling for Shared AI Infrastructure* | [arXiv:2607.02544v1](https://arxiv.org/abs/2607.02544v1), v1 submitted 2026-06-24. **CC BY 4.0**. |
| SNOO | Dominik Kallusky, Vinay Rao, Vishal Nandavanam, Hao-Jun Michael Shi, et al., *SNOO: Step-K Nesterov Outer Optimizer - The Surprising Effectiveness of Nesterov Momentum Applied to Pseudo-Gradients* | [arXiv:2510.15830v1](https://arxiv.org/abs/2510.15830v1), v1 submitted 2025-10-17. **arXiv.org perpetual non-exclusive license**. |
| GPA | Aaron Defazio, Konstantin Mishchenko, Parameswaran Raman, Hao-Jun Michael Shi, et al., *Smoothing DiLoCo with Primal Averaging for Faster Training of LLMs* | [arXiv:2512.17131v3](https://arxiv.org/abs/2512.17131v3), v1 submitted 2025-12-18. **CC BY 4.0**. |
| Outer optimizers in Local SGD | Ahmed Khaled, Satyen Kale, Arthur Douillard, Chi Jin, et al., *Understanding Outer Optimizers in Local SGD: Learning Rates, Momentum, and Acceleration* | [arXiv:2509.10439v3](https://arxiv.org/abs/2509.10439v3), v1 submitted 2025-09-12. **arXiv.org perpetual non-exclusive license**. |
| Local SGD / FedAvg time complexity | Adrien Fradin, Peter Richtárik, Alexander Tyurin, *Local SGD and Federated Averaging Through the Lens of Time Complexity* | [arXiv:2509.23207v1](https://arxiv.org/abs/2509.23207v1), v1 submitted 2025-09-27. **arXiv.org perpetual non-exclusive license**. |
| nanochat + DiLoCo | Alexander Acker, Soeren Becker, Sasho Nedelkoski, Dominik Scheinert, et al., *What happens when nanochat meets DiLoCo?* | [arXiv:2511.13761v1](https://arxiv.org/abs/2511.13761v1), v1 submitted 2025-11-14. **CC BY 4.0**. |

## Verification performed

- Retrieved arXiv abstract pages and HTML full texts for the pinned versions; inspected algorithm definitions, main result tables, scaling/architecture claims, and limitations where present.
- Checked the displayed license text on each retrieved page. MuLoCo's **CC BY-NC-SA 4.0** label is treated as a non-commercial/share-alike restriction on that paper; the note cites and links it only.
- Did **not** run distributed training, communication benchmarks, or GPU experiments. Did **not** download or vendor model weights, checkpoints, datasets, figures, or logs.
- Numerical values are transcribed from the authors' reported tables/text. Where a number is a modeled simulation rather than a physical run (Decoupled DiLoCo chip-count modeling) or a single-paper result, the note labels it.

## Reproducibility and verification limits

- Most results are author-reported and not independently replicated. Small-scale studies (60M–1B) dominate; large-scale evidence is sparse (MuLoCo 15B, DiLoCoX 107B, Decoupled DiLoCo simulated million-chip scale, and the companion decentralized-scale runs).
- Communication-reduction numbers use different baselines and accounting (500× vs data parallel in original DiLoCo; 16× vs DiLoCo for Decoupled Momentum; 97–99% sparsity for SparseLoCo; Streaming/Decoupled variants move peak vs total bandwidth). They should not be compared without the baseline.
- The original DiLoCo comparison uses a specific 8×-batch baseline and a 150M model. Scaling-law and MuLoCo results extend this, but the “DiLoCo beats data parallel” claim remains setup- and tuning-dependent.
- Theory is incomplete. Local SGD time-complexity and outer-optimizer analyses exist, but IsoLoCo has no convergence proof for merging-based outer steps, and deep non-convex behavior is mostly empirical.
- Several methods introduce substantial orthogonalization or memory overhead (MuLoCo, IsoLoCo, Streaming/Decoupled variants). Reported compute savings should be read alongside that overhead.
- Licenses vary; MuLoCo is CC BY-NC-SA 4.0. No upstream code, models, data, or logs are vendored. Code links are for provenance only and were not executed or license-audited.

## Contribution rights and reuse

- **Maintainer authorization (2026-12-22):** the maintainer requested deep research and archive PRs on DiLoCo and distributed-training aggregation, and authorized original notes with exact source pins and caveats. This original note and its metadata are authorized for contribution under **MIT + NO CLAUDE License (MITNC-1.0)**.
- **Scope:** original prose, tables, links, and commentary only. No upstream code, datasets, figures, weights, checkpoints, logs, PDFs, or benchmark/canary tasks are vendored.
- **Upstream rights:** each paper remains under its own declared license as listed above. The note copies no paper text; arXiv non-exclusive and CC BY-NC-SA papers are cited and linked only. Linked code/models remain under their own terms and are not relicensed here.
- **Attribution:** preserve the arXiv identifiers, versions, titles, authors, URLs, and license labels in this file. Do not copy paper text, tables, figures, code, or checkpoints without an applicable license or permission.
- **Verification boundary:** source-verified secondary synthesis, not an independent implementation or benchmark reproduction.
