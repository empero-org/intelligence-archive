# Provenance — Pretraining checkpoint merging

## Scope

This note covers same-trajectory and same-run checkpoint averaging during LLM pretraining. Post-training task-vector merging is covered by `../model-merging/`; cross-run, cross-mixture, and branch merging by `../merging-pretraining-runs/`; mechanisms and failure modes by `../weight-averaging-mechanisms/`. DiLoCo and distributed-training aggregation are covered by `../diloco-family/` and `../decentralized-federated-pretraining/`.

## Primary sources and exact pins

All arXiv HTML versions below were retrieved on **2026-12-22**. License labels are those displayed by the retrieved arXiv HTML/abstract pages; they are recorded as declared terms, not as a rights clearance.

| Topic | Source | Pin and license |
| --- | --- | --- |
| Checkpoint averaging for NMT | Yingbo Gao, Christian Herold, Zijian Yang, Hermann Ney, *Revisiting Checkpoint Averaging for Neural Machine Translation* | [arXiv:2210.11803v1](https://arxiv.org/abs/2210.11803v1), v1 submitted 2022-10-21. **arXiv.org perpetual non-exclusive license**. |
| Early weight averaging / LAWA | Sunny Sanyal, Atula Neerkaje, Jean Kaddour, Abhishek Kumar, Sujay Sanghavi, *Early Weight Averaging meets High Learning Rates for LLM Pre-training* | [arXiv:2306.03241v2](https://arxiv.org/abs/2306.03241v2), v1 submitted 2023-06-05. **CC BY 4.0**. |
| Bayesian-optimized checkpoint merging | Deyuan Liu, Zecheng Wang, Bingning Wang, Weipeng Chen, Chunshan Li, Zhiying Tu, Dianhui Chu, Bo Li, Dianbo Sui, *Checkpoint Merging via Bayesian Optimization in LLM Pretraining* | [arXiv:2403.19390v2](https://arxiv.org/abs/2403.19390v2), v1 submitted 2024-03-28. **CC BY 4.0**. |
| Benchmarking weight averaging | Niccolò Ajroldi, Antonio Orvieto, Jonas Geiping, *When, Where and Why to Average Weights?* | [arXiv:2502.06761v3](https://arxiv.org/abs/2502.06761v3), v1 submitted 2025-02-10. **CC BY 4.0**. |
| Pre-trained Model Averaging (PMA) | Yunshui Li, Yiyuan Ma, Shen Yan, Chaoyi Zhang, Jing Liu, Jianqiao Lu, Ziwen Xu, Mengzhao Chen, Minrui Wang, Shiyi Zhan, Jin Ma, Xunhao Lai, Deyi Liu, Yao Luo, Xingyan Bin, Hongbin Ren, Mingji Han, Wenhao Hao, Bairen Yi, LingJun Liu, Bole Ma, Xiaoying Jia, Xun Zhou, Siyuan Qiao, Liang Xiang, Yonghui Wu, *Model Merging in Pre-training of Large Language Models* | [arXiv:2505.12082v3](https://arxiv.org/abs/2505.12082v3), v1 submitted 2025-05-17. **CC BY 4.0**. |
| WSM | Changxin Tian, Jiapeng Wang, Qian Zhao, Kunlong Chen, Jia Liu, Ziqi Liu, Jiaxin Mao, Wayne Xin Zhao, Zhiqiang Zhang, Jun Zhou, *WSM: Decay-Free Learning Rate Schedule via Checkpoint Merging for LLM Pre-training* | [arXiv:2507.17634v2](https://arxiv.org/abs/2507.17634v2), v1 submitted 2025-07-23. **arXiv.org perpetual non-exclusive license**. |
| Anytime Pretraining | Alexandru Meterez, Pranav Ajit Nair, Depen Morwani, Cengiz Pehlevan, Sham Kakade, *Anytime Pretraining: Horizon-Free Learning-Rate Schedules with Weight Averaging* | [arXiv:2602.03702v2](https://arxiv.org/abs/2602.03702v2), v1 submitted 2026-02-03. **CC BY 4.0**. |
| Extra-Merge | Wenjie Zhou, Bohan Wang, Hongtao Zhang, Chenxi Jia, Wei Chen, Xueqi Cheng, *Extra-Merge: Tracing the Rank-1 Subspace of Model Merging in Language Model Pre-Training* | [arXiv:2605.26484v1](https://arxiv.org/abs/2605.26484v1), v1 submitted 2026-05-26. **CC BY 4.0**. |
| PACE | Kwok Chun Au, Adam Block, *Training for the Model You Return: Improving Optimization for Iterate-Averaged Language Models* | [arXiv:2606.25086v2](https://arxiv.org/abs/2606.25086v2), v1 submitted 2026-06-23. **CC BY 4.0**. |
| Terminal Shrinkage Averaging (TSA) | Adam Ousherovitch, Yixin Wang, *Terminal Shrinkage Averaging Reveals a Schedule-Estimator Interaction in LLM Pretraining* | [arXiv:2609.25482v1](https://arxiv.org/abs/2609.25482v1), v1 submitted 2026-09-21. **CC BY 4.0**. |
| QAM | Shihao Wang, Rui Kong, Xinran Chen, Hui Wu, Qipeng Qian, Jinman Zhao, Jiashu Zhao, Yuchen Li, Jimmy Huang, Dawei Yin, *QAM: Quadratic-Accurate Checkpoint Merging via Sequential Consistency* | [arXiv:2609.35168v1](https://arxiv.org/abs/2609.35168v1), v1 submitted 2026-09-28. **CC BY 4.0**. |
| Lag–noise / LNWA for PTQ | Hanzhang Wang, Tianqi Shen, Zonglin Liu, Junze He, Difan Zou, Ziye Ma, *Understanding the Weight Averaging Mechanism in LLM Training for Post-Training Quantization* | [arXiv:2610.05329v1](https://arxiv.org/abs/2610.05329v1), v1 submitted 2026-10-04. **CC BY 4.0**. |
| Cross-run practice (linked only) | Team OLMo et al., *2 OLMo 2 Furious* | [arXiv:2501.00656v3](https://arxiv.org/abs/2501.00656v3), v1 submitted 2024-12-31. **CC BY 4.0**. Covered in the cross-run note. |
| Cross-run practice (linked only) | Jiang Liu et al., *Instella-MoE Technical Report* | [arXiv:2609.00791v1](https://arxiv.org/abs/2609.00791v1), v1 submitted 2026-09-01. **arXiv.org perpetual non-exclusive license**. Covered in the cross-run note. |

## Verification performed

- Retrieved arXiv abstract pages and HTML full texts for the pinned versions above; inspected method sections, main results, ablations, and stated limitations where present.
- Checked the displayed license text on each retrieved page. The `CC BY 4.0` and `arXiv.org perpetual non-exclusive license` labels above come from the arXiv pages, not from third-party summaries.
- Did **not** run pretraining, fine-tuning, evaluation, or quantization experiments. Did **not** download or vendor model weights, checkpoints, datasets, figures, or result logs into the archive.
- Numerical values in the note are transcribed from the authors' reported tables, figures, or text. Where the abstract and main text report different forms of the same comparison (WSM), both are stated separately.

## Reproducibility and verification limits

- These are **author-reported results**, not independent reproductions. Several use internal, unreleased models and corpora (PMA), or model scales far below frontier pretraining (LAWA, Anytime, Extra-Merge, TSA, QAM, PTQ).
- “Checkpoint merging can replace LR decay” is setup-dependent. WSM and Anytime show competitive results in their settings; the AlgoPerf study finds averaging complements annealing; WSM finds merge+decay not complementary. The note keeps these separate rather than collapsing them into one claim.
- Gains are often small and may be within noise at the reported sample sizes. TSA's depth-22 record claim is explicitly preliminary (one of three seeds met the threshold). Extra-Merge and Mix Merge report small average gains.
- Several methods require validation data for checkpoint selection, weight search, or extrapolation line search. The evaluation cost and selection-overfitting risk are not always quantified by the papers.
- Merge-time implementation details (mixed precision, key layout, accumulation order, EMA buffers, optimizer state) can change exact weights. The papers do not all release code or exact merge scripts.
- This note is original prose and source pins only. No paper text is reproduced at length, and no upstream artifacts are vendored.

## Contribution rights and reuse

- **Maintainer authorization (2026-12-22):** the maintainer requested deep research and archive PRs on model merging of checkpoints during pretraining and authorized original notes with exact source pins and explicit caveats. This original note and its metadata are authorized for contribution under **MIT + NO CLAUDE License (MITNC-1.0)**.
- **Scope:** original prose, tables, links, and commentary only. No upstream code, datasets, figures, weights, checkpoints, logs, PDFs, or benchmark/canary tasks are vendored.
- **Upstream rights:** each paper remains under its own declared license as listed above. CC BY 4.0 papers permit reuse with attribution, but this note does not copy their text; the arXiv non-exclusive papers are cited and linked only. All third-party rights remain with their owners.
- **Attribution:** preserve the arXiv identifiers, versions, titles, authors, URLs, and license labels in this file. Do not copy paper text, tables, figures, or code without an applicable license or permission.
- **Verification boundary:** source-verified secondary synthesis, not an independent implementation or benchmark reproduction.
