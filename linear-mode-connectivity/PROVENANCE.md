# Provenance — Linear mode connectivity and symmetry alignment

## Scope

This note covers linear mode connectivity (LMC), permutation/rotation/invertible symmetries, symmetry-aware merging for independently trained Transformers, width/calibration effects, positional-encoding effects, MoE symmetry, non-local merging and variance collapse, and billion-parameter LMC evidence. Same-base checkpoint merging is in `../pretraining-checkpoint-merging/`; cross-run merging in `../merging-pretraining-runs/`; mechanisms in `../weight-averaging-mechanisms/`.

## Primary sources and exact pins

All arXiv HTML versions below were retrieved on **2026-12-22**. License labels are those displayed by the retrieved arXiv pages and are recorded as declared terms, not as a rights clearance.

| Topic | Source | Pin and license |
| --- | --- | --- |
| LMC and lottery ticket | Jonathan Frankle, Gintare Karolina Dziugaite, Daniel M. Roy, Michael Carbin, *Linear Mode Connectivity and the Lottery Ticket Hypothesis* | [arXiv:1912.05671v4](https://arxiv.org/abs/1912.05671v4), v1 submitted 2019-12-11. **arXiv.org perpetual non-exclusive license**. |
| Transfer and shared basin | Behnam Neyshabur, Hanie Sedghi, Chiyuan Zhang, *What is being transferred in transfer learning?* | [arXiv:2008.11687v2](https://arxiv.org/abs/2008.11687v2), v1 submitted 2020-08-26. **arXiv.org perpetual non-exclusive license**. |
| Permutation-invariance conjecture | Rahim Entezari, Hanie Sedghi, Olga Saukh, Behnam Neyshabur, *The Role of Permutation Invariance in Linear Mode Connectivity of Neural Networks* | [arXiv:2110.06296v2](https://arxiv.org/abs/2110.06296v2), v1 submitted 2021-10-12. **CC BY-NC-SA 4.0**. |
| Linear connectivity and generalization strategies | Jeevesh Juneja, Rachit Bansal, Kyunghyun Cho, João Sedoc, *Linear Connectivity Reveals Generalization Strategies* | [arXiv:2205.12411v5](https://arxiv.org/abs/2205.12411v5), v1 submitted 2022-05-24. **CC BY-SA 4.0**. |
| Git Re-Basin | Samuel K. Ainsworth, Jonathan Hayase, Siddhartha Srinivasa, *Git Re-Basin: Merging Models modulo Permutation Symmetries* | [arXiv:2209.04836v6](https://arxiv.org/abs/2209.04836v6), v1 submitted 2022-09-11. **CC BY 4.0**. |
| OT-Fusion | Sidak Pal Singh, Martin Jaggi, *Model Fusion via Optimal Transport* | [arXiv:1910.05653v6](https://arxiv.org/abs/1910.05653v6), v1 submitted 2019-10-12. **CC BY 4.0**. Code linked in paper: <https://github.com/sidak/otfusion> (not inspected or executed). |
| Landscaping LMC | Sidak Pal Singh, Linara Adilova, Michael Kamp, Asja Fischer, *Landscaping Linear Mode Connectivity* | [arXiv:2406.16300v1](https://arxiv.org/abs/2406.16300v1), v1 submitted 2024-06-24. **CC BY 4.0**. |
| Merging at scale | Prateek Yadav, Tu Vu, Jonathan Lai, Alexandra Chronopoulou, et al., *What Matters for Model Merging at Scale?* | [arXiv:2410.03617v1](https://arxiv.org/abs/2410.03617v1), v1 submitted 2024-10-04. **CC BY 4.0**. |
| Non-local merging / variance collapse | Ekansh Sharma, Daniel M. Roy, Gintare Karolina Dziugaite, *The Non-Local Model Merging Problem: Permutation Symmetries and Variance Collapse* | [arXiv:2410.12766v1](https://arxiv.org/abs/2410.12766v1), v1 submitted 2024-10-16. **arXiv.org perpetual non-exclusive license**. |
| Permutation-invariance width theory | Keyao Zhan, Puheng Li, Lei Wu, *Analyzing the Role of Permutation Invariance in Linear Mode Connectivity* | [arXiv:2503.06001v2](https://arxiv.org/abs/2503.06001v2), v1 submitted 2025-03-08. **CC BY-NC-SA 4.0**. |
| Rotation symmetry in attention | Binchi Zhang, Zaiyi Zheng, Zhengzhang Chen, Jundong Li, et al., *Beyond the Permutation Symmetry of Transformers: The Role of Rotation for Model Fusion* | [arXiv:2502.00264v2](https://arxiv.org/abs/2502.00264v2), v1 submitted 2025-02-01. **CC BY 4.0**. Code linked in paper: <https://github.com/zhengzaiyi/RotationSymmetry> (not inspected or executed). |
| Generalized LMC for Transformers | Alexander Theus, Alessandro Cabodi, Sotiris Anagnostidis, Antonio Orvieto, et al., *Generalized Linear Mode Connectivity for Transformers* | [arXiv:2506.22712v2](https://arxiv.org/abs/2506.22712v2), v1 submitted 2025-06-28. **arXiv.org perpetual non-exclusive license**. |
| Width without permutations / LEWC | Akira Ito, Masanori Yamada, Daiki Chijiwa, Atsutoshi Kumagai, *Do We Really Need Permutations? Impact of Model Width on Linear Mode Connectivity* | [arXiv:2510.08023v3](https://arxiv.org/abs/2510.08023v3), v1 submitted 2025-10-09. **arXiv.org perpetual non-exclusive license**. |
| Positional-encoding effects | Viet-Hoang Tran, Vinh Khanh Bui, Van-Hoan Trinh, Tan Lai Ngoc, et al., *Functional Equivalence in Attention: A Comprehensive Study with Applications to Linear Mode Connectivity* | [arXiv:2606.17830v1](https://arxiv.org/abs/2606.17830v1), v1 submitted 2026-06-16. **CC BY 4.0**. |
| Neuron identifiability | Vincent Bürgin, Daniel Herbst, Ya-Wei Eileen Lin, Stefanie Jegelka, et al., *Beyond Structural Symmetries: Linear Mode Connectivity via Neuron Identifiability* | [arXiv:2606.04754v2](https://arxiv.org/abs/2606.04754v2), v1 submitted 2026-06-03. **CC BY 4.0**. |
| MoE LMC | Viet-Hoang Tran, Van Hoan Trinh, Khanh Vinh Bui, Tan M. Nguyen, *On Linear Mode Connectivity of Mixture-of-Experts Architectures* | [arXiv:2509.11348v2](https://arxiv.org/abs/2509.11348v2), v1 submitted 2025-09-14. **CC BY 4.0**. |
| Scaling LMC / LMC-DM | Tianyi Li, Zhiqiang Shen, *Scaling Linear Mode Connectivity and Merging to Billion Parameter Pretrained Transformers* | [arXiv:2606.23607v1](https://arxiv.org/abs/2606.23607v1), v1 submitted 2026-06-22. **CC BY 4.0**. Code linked in paper: <https://github.com/VILA-Lab/Dual-Learned-Matching> (not inspected or executed). |
| Reciprocal orthogonality | Akira Ito, Daiki Chijiwa, Atsutoshi Kumagai, *Permutation-Based Pre-trained Model Merging via Reciprocal Orthogonality* | [arXiv:2611.13016v1](https://arxiv.org/abs/2611.13016v1), v1 submitted 2026-11-09. **CC BY 4.0**. |

## Verification performed

- Retrieved arXiv abstract pages and HTML full texts for the pinned versions; inspected definitions, algorithm descriptions, main results, and stated limitations where present.
- Checked the displayed license text on each retrieved page. Several foundational papers are CC BY-NC-SA or CC BY-SA; they are cited and linked only, not copied or relicensed.
- Did **not** run alignment, merging, or evaluation experiments. Did **not** download or vendor model weights, checkpoints, datasets, figures, or logs.
- Numerical values are transcribed from the authors' reported tables/text; definitions and metrics (e.g. loss barrier) are not identical across all papers.

## Reproducibility and verification limits

- The results are **author-reported**, not independently replicated for this note. Most foundational results (Git Re-Basin, OT-Fusion, permutation theory) are on MLPs/CNNs/ResNets, small vision models, or two-layer theoretical settings; only a few papers (2506.22712, 2606.23607, 2611.13016, 2606.17830) address modern Transformers, and only 2606.23607 reaches 6.9B–7B scale.
- The permutation-invariance conjecture is not a general theorem. Theoretical results carry architecture and distribution assumptions; the 2503.06001 analysis is for two-layer ReLU teacher-student networks.
- Width and temperature calibration (2510.08023) can produce LMC without permutations, complicating attribution of performance to a particular symmetry-alignment method.
- Positional encodings, normalization, GLU/MoE structure, and tied parameters change the symmetry group; results from GPT-2/ViT do not automatically transfer to RoPE-based LLMs or other architectures.
- Low interpolation barriers are not downstream accuracy. Git Re-Basin reports a merged model beating inputs in test loss but not accuracy in one independent-dataset experiment; 2606.23607 notes OLMo-7B has a much higher barrier (1.53) than Pythia-6.9B (0.18).
- Code links are for provenance only and were not executed or license-audited.
- No upstream code, data, weights, checkpoints, figures, or logs are vendored.

## Contribution rights and reuse

- **Maintainer authorization (2026-12-22):** the maintainer requested deep research and archive PRs on model merging of checkpoints during pretraining, including independently trained checkpoints, and authorized original notes with exact source pins and caveats. This original note and its metadata are authorized for contribution under **MIT + NO CLAUDE License (MITNC-1.0)**.
- **Scope:** original prose, tables, links, and commentary only. No upstream code, datasets, figures, weights, checkpoints, logs, PDFs, or benchmark/canary tasks are vendored.
- **Upstream rights:** each paper remains under its own declared license as listed above. CC BY-NC-SA and CC BY-SA papers are cited and linked only; CC BY papers are paraphrased with attribution. Linked code/models remain under their own terms and are not relicensed here.
- **Attribution:** preserve the arXiv identifiers, versions, titles, authors, URLs, and license labels in this file. Do not copy paper text, tables, figures, code, or checkpoints without an applicable license or permission.
- **Verification boundary:** source-verified secondary synthesis, not an independent implementation or benchmark reproduction.
