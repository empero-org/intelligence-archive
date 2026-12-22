# Provenance — Merging across pretraining runs

## Scope

This note covers merging checkpoints or models from different pretraining or mid-training runs: nearby data mixtures, independently forked trajectories, continual-pretraining experts, and independently trained Transformers. Same-trajectory checkpoint averaging is covered by `../pretraining-checkpoint-merging/`; mechanisms and failure modes by `../weight-averaging-mechanisms/`. Distributed-training aggregation is covered by `../diloco-family/` and `../decentralized-federated-pretraining/`.

## Primary sources and exact pins

All arXiv HTML versions below were retrieved on **2026-12-22**. License labels are those displayed by the retrieved arXiv pages and are recorded as declared terms, not as a rights clearance.

| Topic | Source | Pin and license |
| --- | --- | --- |
| OLMo 2 checkpoint soups | Team OLMo et al., *2 OLMo 2 Furious* | [arXiv:2501.00656v3](https://arxiv.org/abs/2501.00656v3); v1 submitted 2024-12-31. **CC BY 4.0**. |
| Instella-MoE mid-training soup | Jiang Liu et al., *Instella-MoE Technical Report* | [arXiv:2609.00791v1](https://arxiv.org/abs/2609.00791v1), v1 submitted 2026-09-01. **arXiv.org perpetual non-exclusive license**. |
| Mix Merge | Bing Liu et al., *Mix Merge: Improving LLM Pre-Training by Merging Across Data Mixtures* | [arXiv:2612.34421v1](https://arxiv.org/abs/2612.34421v1), v1 submitted 2026-12-21. **arXiv.org perpetual non-exclusive license**. |
| DeMix (data-mixture proxy via merging) | Shengrui Li, Fei Zhao, Kaiyan Zhao, Jieying Ye, Haifeng Liu, Fangcheng Shi, Zheyong Xie, Yao Hu, Shaosheng Cao, *Decouple Searching from Training: Scaling Data Mixing via Model Merging for Large Language Model Pre-training* | [arXiv:2602.00747v1](https://arxiv.org/abs/2602.00747v1), v1 submitted 2026-01-31. **arXiv.org perpetual non-exclusive license**. Code link in paper: <https://github.com/Lucius-lsr/DeMix> (not inspected or executed). |
| Trajectory Soup | Zhehao Huang et al., *Trajectory Soup: Pushing the Compute-Scaling Frontier of LLM Mid-training via Diverse Trajectories* | [arXiv:2609.37169v1](https://arxiv.org/abs/2609.37169v1), v1 submitted 2026-09-29. **arXiv.org perpetual non-exclusive license**. |
| Merging continual-pretraining models | Kentaro Ueda, François Portet, Hirohiko Suwa, Keiichi Yasumoto, *Merging Continual Pretraining Models for Domain-Specialized LLMs: A Case Study in Finance* | [arXiv:2511.02451v1](https://arxiv.org/abs/2511.02451v1), v1 submitted 2025-11-04. **CC BY 4.0**. |
| Scaling LMC to billion-parameter Transformers | Tianyi Li, Zhiqiang Shen, *Scaling Linear Mode Connectivity and Merging to Billion Parameter Pretrained Transformers* | [arXiv:2606.23607v1](https://arxiv.org/abs/2606.23607v1), v1 submitted 2026-06-22. **CC BY 4.0**. Code link in paper: <https://github.com/VILA-Lab/Dual-Learned-Matching> (not inspected for license in this note). |
| Reciprocal-orthogonality permutation merging | Akira Ito, Daiki Chijiwa, Atsutoshi Kumagai, *Permutation-Based Pre-trained Model Merging via Reciprocal Orthogonality* | [arXiv:2611.13016v1](https://arxiv.org/abs/2611.13016v1), v1 submitted 2026-11-09. **CC BY 4.0**. |
| Expert training duration (fine-tune boundary) | Nikita Kozodoi, Zainab Afolabi, Jack Butler, *Are we Merging the Right Models? Impact of Expert Training Duration on Model Merging for LLMs* | [arXiv:2607.11997v2](https://arxiv.org/abs/2607.11997v2), v1 submitted 2026-07-13. **arXiv.org perpetual non-exclusive license**. |
| Exclusive-knowledge retention (fine-tune boundary) | Jinyu Tian, *Weight Averaging Silently Drops Exclusive Knowledge: Retention and Allocation in Language Model Merging* | [arXiv:2612.30467v1](https://arxiv.org/abs/2612.30467v1), v1 submitted 2026-12-18. **arXiv.org perpetual non-exclusive license**. |

## Verification performed

- Retrieved arXiv abstract pages and HTML full texts for the pinned versions above; inspected methods, main results, ablations, and limitations where present.
- For OLMo 2 and Instella-MoE, inspected the specific checkpoint-souping sections and the reported comparison tables. For Mix Merge and Trajectory Soup, inspected the principal result tables, algorithm definitions, and stated limitations.
- Checked the displayed license text on each retrieved page. The arXiv non-exclusive labels and CC BY 4.0 labels above come from arXiv, not from third-party summaries.
- Did **not** run training, merging, or evaluation. Did **not** download or vendor model weights, checkpoints, datasets, figures, or result logs into the archive.
- Numerical values are transcribed from the authors' reported tables or text; values that are averages over heterogeneous benchmarks are labeled as such.

## Reproducibility and verification limits

- The results are **author-reported**, not independently reproduced for this note. Mix Merge and Trajectory Soup use specific MoE families and internal training setups; CPT merging uses one Llama-3-8B base and three public CPT experts; Instella-MoE is one model family; LMC-DM and reciprocal orthogonality test specific open checkpoints.
- Scale coverage is uneven: Mix Merge reports a large gain at 124B but a much smaller gain at 7.9B; Trajectory Soup’s default model is 7.9B with a 2B reproduction; LMC-DM reports low barriers through Pythia-6.9B but a higher barrier for OLMo-7B; CPT merging is 8B. Frontier-scale generality is not established.
- Theory is mostly local quadratic or convex and explains variance reduction and weighting, not a universal downstream ordering.
- Checkpoint and coefficient selection use validation data in several methods, so reported gains can be selection-biased unless a separate test set is reported. Evaluation cost is real and is not included in token-based compute comparisons in all papers.
- LMC-DM code is linked by the paper but was not inspected or executed here. No upstream code or checkpoints are vendored.
- The two fine-tune caution papers are a **different regime** from pretraining checkpoints; they are included only as boundary evidence and are labeled as such in the note.

## Contribution rights and reuse

- **Maintainer authorization (2026-12-22):** the maintainer requested deep research and archive PRs on model merging of checkpoints during pretraining, including cross-run and distributed settings, and authorized original notes with exact pins and caveats. This original note and its metadata are authorized for contribution under **MIT + NO CLAUDE License (MITNC-1.0)**.
- **Scope:** original prose, tables, links, and commentary only. No upstream code, datasets, figures, weights, checkpoints, logs, PDFs, or benchmark/canary tasks are vendored.
- **Upstream rights:** each paper remains under its own declared license. CC BY 4.0 papers permit reuse with attribution, but this note copies no paper text; arXiv non-exclusive papers are cited and linked only. Linked models, checkpoints, and code remain under their own terms and are not relicensed here.
- **Attribution:** preserve the arXiv identifiers, versions, titles, authors, URLs, and license labels in this file. Do not copy paper text, tables, figures, code, or checkpoint files without an applicable license or permission.
- **Verification boundary:** source-verified secondary synthesis, not an independent implementation or benchmark reproduction.
