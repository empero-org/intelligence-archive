# Provenance -- Nesterov Policy Optimization

## Scope

This note covers *Nesterov Policy Optimization* (NPO): an off-policy RL algorithm for LLM post-training that pairs a Policy Mirror Descent update with a Nesterov-updated moving anchor policy, and reports results on Qwen3.6-35B-A3B under asynchronous rollouts with simulated FP4 quantization. It records the method, the reported numbers, the ablations, the inspected implementation repository, and the verification limits of a secondary summary.

## Boundary with existing archive material

Checked 2026-12-27 against `origin/main` at commit `d34578905d038bfcd8dae00b493032ea9e4f5e0b`. No `nesterov-policy-optimization/`, `npo/`, `policy-mirror-descent/`, or `off-policy-rl/` folder exists, and a repository-wide text search for `Nesterov Policy`, `2612.41057`, `Policy Mirror Descent`, and `ratio-free` returned no hits outside this contribution. The nearest neighbours are stated rather than duplicated in the README: `../rlvr-grpo/` (on-policy RLVR and the GRPO family), `../pivotrl/` (agentic RL from SFT trajectories), `../preference-optimization/` (reward models, PPO/RLHF, DPO), and the mirrored entries `pretrain-index/optimization/optimizers/sgd-momentum-and-nesterov.md` (optimizer momentum, name collision only) and `pretrain-index/optimization/objectives-losses/rlp-and-quiet-star-reasoning-pretraining.md` (verifier-free pretraining objectives).

## Primary source and exact pin

| Item | Detail |
|---|---|
| Paper | Yuzhong Zhao, Lingjie Jiang, Yilin Jia, Xun Wu, Daixuan Cheng, Tengchao Lv, Zhiliang Peng, Shaohan Huang, Li Dong, Lei Cui, and Furu Wei, *Nesterov Policy Optimization* |
| Affiliation stated in the HTML | Microsoft Research, `https://aka.ms/GeneralAI` |
| Pin | [arXiv:2612.41057v1](https://arxiv.org/abs/2612.41057v1), submitted 24 December 2026 14:32 UTC; TeX source size 6,110 KB |
| Categories | cs.LG (primary), cs.CL |
| DOI | [10.48550/arXiv.2612.41057](https://doi.org/10.48550/arXiv.2612.41057) |
| License | **CC BY 4.0**, displayed on the v1 abstract page as `http://creativecommons.org/licenses/by/4.0/` |
| Retrieval | arXiv API record, abstract page, and HTML full text fetched 2026-12-27 from `https://arxiv.org/abs/2612.41057v1` and `https://arxiv.org/html/2612.41057v1` |
| Material used | Paraphrased method description, re-typeset equations, transcribed numeric results, and original commentary. No paper text, figures, tables, code, or data are vendored. |

## Discovery pointer

The paper was surfaced to the maintainer through an X post by **PapersWithCode (@paperswithcodee)**, created 2026-12-25 18:31 UTC: <https://x.com/paperswithcodee/status/2136530209629159788>. It was read through the FxTwitter API (<https://api.fxtwitter.com/paperswithcodee/status/2136530209629159788>) on 2026-12-27. The post is secondary commentary and a discovery pointer only; no post text, image, or video is reproduced, and none of its characterizations are used as evidence for a technical claim.

## Implementation repository inspected

| Item | Detail |
|---|---|
| Repository | [callsys/NPO](https://github.com/callsys/NPO) |
| Pin | commit `0d1c3adea0787517a98e5ece5127f8dbd8ce66c7`, committed 2026-12-26 05:07 UTC |
| Size | about 37 MB; default branch `main` |
| Root contents at the pin | `.gitattributes`, `.gitignore`, `.gitmodules`, `README.md`, `assets/`, `docs/`, `experiments/`, `tools/`, `verl-npo/` |
| License | **No root `LICENSE` file** was present in the pinned root listing, and the GitHub API reported no detected license. The repository is therefore recorded as unlicensed for reuse. |
| README claims inspected | The repository is described as containing the training code, evaluation code, the settings of every experiment, and the raw training and evaluation logs, with 32 runs in 5 groups; `verl-npo/` is described as [verl](https://github.com/verl-project/verl) at commit `b17218ba` plus 27 added and 30 modified files (about 1,300 lines added, 220 replaced); the stated environment is Python 3.12, torch 2.11.0, vllm 0.24.0, transformers 5.10.4, ray 2.60.0, flash-attn 2.8.3; the 35B runs are described as 4 nodes of 8 A100-80G (2 trainer, 2 rollout nodes). |
| Use in this note | Read-only inspection of repository metadata, the root listing, and the README. No code, configuration, or log file was downloaded, executed, or reproduced. |

## Verification performed

- Fetched the arXiv API record for `id_list=2612.41057` and confirmed title, authors, submission date, categories, and the code link printed in the abstract.
- Fetched the versioned abstract page and confirmed the license displayed for v1 (CC BY 4.0) and the submission history.
- Fetched the v1 HTML full text and read the abstract, introduction, related work, Sections 3.1-3.3 (formulation, practical objective, gradient and anchor analysis), Sections 4.1-4.3 (setup, main results, ablation), the conclusion, and Appendices A-D, including Tables 1-7 and the Figure 2-5 captions.
- Extracted the MathML `alttext` strings from the HTML and aligned them with the text placeholders so the equations and the hyperparameter values quoted in the README (`beta`, `alpha`, `G = 8`, top-K = 128, learning rates 2e-6 and 5e-6, 3,200 and 1,600 updates, response limits 4,096 and 2,048, mean lags) could be read without guessing. The equations in the note are re-typeset in ASCII from those expressions, not copied.
- Inspected the GitHub API metadata, the pinned commit, and the pinned root listing for `callsys/NPO`; read the repository README and its experiment/docs directory listing.
- **Did not** run any training, evaluation, rollout, or test; did not download model weights, checkpoints, datasets, logs, figures, or code; did not reproduce any reported number.

## Reproducibility and verification limits

- Single v1 preprint; all experimental values are author-reported and configuration-specific, and none was independently replicated for this note.
- The main tables report **one training run per configuration** and select the peak of 21 evaluations (11 for Math) on the same evaluation set that is reported. The note therefore presents the peak and the final-update numbers separately and treats cross-method gaps of a few points as unresolved.
- The comparison is not matched on every axis: mean policy lag differs by method (for example 2.73 for NPO versus 2.46 for GRPO on Countdown), the dagger variants use sampler log-probabilities instead of trainer recomputation, and "FP4" refers to simulated W4A16 group-128 rounding of rollout weights, not FP4 training kernels or hardware.
- Hyperparameters were fixed at `beta = 0.99`, `alpha = 0.90` for all main runs; the only sweep is the Qwen3.5-2B Countdown ablation (1,600 updates), whose `Delta PPL` values are all positive. The near-zero perplexity shifts are reported at 35B and are not established as a scaling trend.
- General capability is measured only as perplexity on a 701-document nine-domain corpus (360 for the ablation), computed relative to each run's step-0 value. No downstream non-reasoning benchmark is reported.
- Per-update wall-clock and memory, including the extra reference/anchor worker and the FP32 anchor copy, are not reported, so the accuracy gains are not compute-normalized.
- The released repository would permit reproduction in principle (per-run settings, run scripts, and logs are described), but it was not executed here, its logs were not downloaded, and no root license file was found at the pin, so its contents are not reusable from this archive without separate rights review.
- Numbers in the note were transcribed from HTML tables whose math is rendered as MathML; transcription errors are possible where a value sits inside a math element. Where a value could not be read cleanly, the cell says so rather than being filled in.

## Contribution rights and reuse

- **Maintainer authorization (2026-12-27):** the maintainer asked for these linked items to be checked and, where they fit the archive, turned into a note and pull request. This original note and its metadata are authorized for contribution under **MIT + NO CLAUDE License (MITNC-1.0)**.
- **Scope:** original prose, re-typeset equations, transcribed numeric tables, source pins, and commentary only. No paper PDF, HTML, figures, tables, code, logs, configuration files, weights, checkpoints, or benchmark tasks are vendored.
- **Upstream rights:** the paper is **CC BY 4.0**; attribution and the license link are preserved here and in the README, and the paper is not relicensed. The `callsys/NPO` repository had no root license file at the inspected commit, so nothing from it is reproduced or reused. The verl project referenced by that repository has its own license, which was not audited here because no verl code is used.
- **Attribution:** preserve the full author list, title, arXiv identifier and version, submission date, and the CC BY 4.0 link when citing or reusing this summary.
- **Verification boundary:** source-verified secondary synthesis of one v1 preprint, not an independent implementation, benchmark reproduction, or legal clearance of the released code.
