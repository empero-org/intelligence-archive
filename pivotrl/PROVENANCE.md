# Provenance — PivotRL

## Source and exact pins

- **Paper:** Junkeun Yi, Damon Mosk-Aoyama, Baihe Huang, Ritu Gala, Charles Wang, Sugam Dipak Devare, Khushi Bhardwaj, Abhibha Gupta, Oleksii Kuchaiev, Jiantao Jiao, Jian Zhang, and Venkat Srinivasan, *PivotRL: High Accuracy Agentic Post-Training at Low Compute Cost*.
  - [arXiv:2603.21383v1 abstract](https://arxiv.org/abs/2603.21383v1)
  - [arXiv:2603.21383v1 HTML](https://arxiv.org/html/2603.21383v1)
  - [arXiv:2603.21383v1 PDF](https://arxiv.org/pdf/2603.21383v1)
  - Submitted **22 March 2026 19:59:48 UTC**; DOI <https://doi.org/10.48550/arXiv.2603.21383>.
  - The arXiv HTML identifies **CC BY 4.0**: <https://creativecommons.org/licenses/by/4.0/>.
- **Discovery post:** X post by **leb (@khazzz1c)**, created **2026-12-22 12:18:13 UTC**: <https://x.com/khazzz1c/status/2135349184614342724>. Retrieved through the FxTwitter API: <https://api.fxtwitter.com/khazzz1c/status/2135349184614342724>. This is secondary commentary and a discovery pointer only; no post text or images are reproduced.
- **Frameworks cited by the paper:**
  - `NVIDIA-NeMo/Gym`, inspected revision `b35c52697ebb2384dcf3e39669fcbb35241f33e3`. Apache-2.0 license: <https://raw.githubusercontent.com/NVIDIA-NeMo/Gym/b35c52697ebb2384dcf3e39669fcbb35241f33e3/LICENSE>.
  - `NVIDIA-NeMo/RL`, inspected revision `2444c9b699d5287d864c6e3238aa5d2e08dda439`. Apache-2.0 license: <https://raw.githubusercontent.com/NVIDIA-NeMo/RL/2444c9b699d5287d864c6e3238aa5d2e08dda439/LICENSE>.
  - These are frameworks cited by the paper, **not a dedicated PivotRL implementation repository**. No dedicated PivotRL implementation link was identified in the reviewed paper HTML.
- **Related dataset artifact:** `nvidia/Nemotron-RL-Agentic-Conversational-Tool-Use-Pivot-v1`, revision `e73aa08741716fd0c37981f0809bb91473aab6ae`, not gated, declared **CC BY-4.0**.
  - Raw README: <https://huggingface.co/datasets/nvidia/Nemotron-RL-Agentic-Conversational-Tool-Use-Pivot-v1/raw/e73aa08741716fd0c37981f0809bb91473aab6ae/README.md>.
  - The card describes a synthetic conversational tool-use RL dataset and lists 170,320 training records at approximately 3.0 GB. It is a related Nemo Gym dataset artifact, **not asserted to be the complete dataset used in every PivotRL experiment**. No dataset rows were downloaded.
- **Secondary context:** [Anthropic's alignment training interventions](https://alignment.anthropic.com/training/interventions/), rendered dated **21 December 2026**. The page describes a high-level overview and explicitly says it is not a prescriptive guide. Its license was not assessed; no text is vendored, and it is not used as evidence for PivotRL's numerical claims.

## Verification performed

- Retrieved the X post through the FxTwitter API and inspected its text and outbound links. Did not reproduce the post or its images.
- Retrieved the arXiv v1 abstract and HTML full text and inspected the abstract, method, theoretical analysis, experiments, conclusion, and Appendix A experiment details. The HTML identifies **CC BY 4.0**.
- Inspected GitHub repository metadata and raw `LICENSE` files at the pinned Nemo Gym and Nemo RL revisions; both are **Apache-2.0**.
- Inspected the Hugging Face dataset API and raw README at the pinned dataset revision; the card declares **CC BY-4.0** and is not gated. Did not download dataset rows.
- Inspected the Anthropic interventions page as secondary context only.
- Did **not** run upstream training, evaluation, tests, or smoke tests. Did **not** independently reproduce any experimental result. Did **not** download model weights, checkpoints, dataset rows, or figures into the archive.

## Reproducibility and verification limits

- All experimental results are **author-reported and configuration-specific**, not independently reproduced measurements.
- In-domain results are not uniform: SWE-Bench Verified is **32.67 for PivotRL versus 37.40 for SFT (-4.73)**, despite the paper's positive average across domains.
- OOD averages can hide individual regressions; some OOD benchmarks still decline for PivotRL.
- The E2E RL comparison is specific to the SWE-Bench setup and its rollout-turn and wall-clock accounting; it is not a universal compute claim.
- The large-scale Nemotron result is a **mixed-environment pipeline**, not an isolated PivotRL ablation; other RL environments handle reasoning and chat.
- Local verifiers differ by domain and can be coarse. The SWE-Bench local verifier matches tool-call names only and does not score tool arguments or patch quality at every turn.
- The tau2-Bench ablation's strict-reward row also uses unfiltered candidates (`D_cand`), so the paper's "remove one at a time" wording is not a clean single-component ablation for that row.
- The reviewed paper HTML links to Nemo Gym/Nemo RL frameworks and a related dataset; it does not identify a dedicated PivotRL implementation repository in those reviewed links. Do not infer one.
- No upstream training, evaluation, or tests were run. No paper PDF, post text/images, code, dataset rows, figures, weights, checkpoints, logs, or benchmark/canary tasks are vendored.

## Contribution rights and reuse

- **Maintainer authorization (2026-12-22):** the maintainer requested research and PRs for the linked posts and explicitly approved proceeding with both using original summaries and explicit unresolved-rights caveats. This original note and its metadata are authorized for contribution under **MIT + NO CLAUDE License (MITNC-1.0)**.
- **Scope:** original prose, source pins, and commentary only. No upstream paper PDF, post text/images, code, datasets, figures, weights, checkpoints, logs, or benchmark/canary tasks are vendored.
- **Upstream rights:** the paper remains **CC BY 4.0**. Nemo Gym and Nemo RL remain **Apache-2.0** at the inspected commits. The related dataset card declares **CC BY-4.0**. These licenses do not automatically cover other linked materials. The Anthropic interventions page's license was not assessed, and no text from it is vendored. Nothing in this contribution relicenses third-party material.
- **Attribution:** preserve the full paper citation, arXiv version, CC BY link, repository commit pins and license URLs, dataset revision and license, post URL, and secondary-context caveats listed above.
- **Verification boundary:** this is source-verified secondary synthesis, not an independent implementation or benchmark reproduction. Reported experimental values remain the authors' claims and were not independently replicated.
