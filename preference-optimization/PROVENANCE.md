# Provenance

- Contributor and account mapping: this note is authored within the Intelligence Archive swarm (Hermes `ia-writer` stage) under the swarm maintainer's authorization. The maintainer, who is the author of record for this repository's prior notes (including `dense-to-moe`), is recorded there as `CroudGoat` on GitHub and `CloudGoat` on Hugging Face, the same person. The final pull-request author account is confirmed at submission time by the maintainer; this file records the maintainer as the authorizing party.
- Material contributed here: an original synthesis note (`README.md` and this file), contributed under this repository's MITNC-1.0 license. That license covers these notes only; it does not clear or relicense any third-party paper, dataset, model, or code.
- Boundary with existing archive material, checked 2026-12-20 against commit 21aa420: no `preference-optimization`, `rlhf`, `dpo`, `ppo`, or `reward-modeling` folder exists, and no mirrored `pretrain-index` entry covers preference optimization. The note states its boundary against the separate `rlvr-grpo` topic (RLVR, GRPO, and reasoning RL), [pivotrl](../pivotrl/README.md) (agentic RL), [rl-task-generation](../rl-task-generation/README.md) (verifiable-reward RL and synthetic task generation), [energy-based-fine-tuning](../energy-based-fine-tuning/README.md) (EBFT), [refusal-removal-methods](../refusal-removal-methods/README.md) (refusal editing), [agentic-environments](../agentic-environments/README.md), [latent-feedback](../latent-feedback/README.md), and [classic-energy-based-models](../classic-energy-based-models/README.md). It does not re-collect or re-argue their sources.

## Literature cited by exact arXiv identifier and version

All versions and license links were retrieved from the arXiv abstract pages on 2026-12-20. License terms are as displayed on those pages; arXiv open access is not treated as a reuse license.

| arXiv id and version | Short name | arXiv license displayed on 2026-12-20 |
| --- | --- | --- |
| 1706.03741v4 | Deep Reinforcement Learning from Human Preferences | arXiv nonexclusive-distrib 1.0 |
| 1707.06347v2 | PPO | arXiv nonexclusive-distrib 1.0 |
| 1909.08593v2 | Fine-Tuning Language Models from Human Preferences | arXiv nonexclusive-distrib 1.0 |
| 2009.01325v3 | Learning to Summarize from Human Feedback | arXiv nonexclusive-distrib 1.0 |
| 2203.02155v1 | InstructGPT | arXiv nonexclusive-distrib 1.0 |
| 2204.05862v1 | Helpful and Harmless Assistant with RLHF | CC BY 4.0 |
| 2212.08073v1 | Constitutional AI | CC BY 4.0 |
| 2210.10760v1 | Scaling Laws for Reward Model Overoptimization | arXiv nonexclusive-distrib 1.0 |
| 2305.18290v3 | DPO | CC BY 4.0 |
| 2305.10425v1 | SLiC-HF | CC BY 4.0 |
| 2305.14387v4 | AlpacaFarm | arXiv nonexclusive-distrib 1.0 |
| 2306.05685v4 | Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena | arXiv nonexclusive-distrib 1.0 |
| 2307.04964v2 | Secrets of RLHF in Large Language Models Part I: PPO | CC BY 4.0 |
| 2307.15217v2 | Open Problems and Fundamental Limitations of RLHF | CC BY 4.0 |
| 2309.00267v3 | RLAIF vs. RLHF | CC BY 4.0 |
| 2310.01377v2 | UltraFeedback | CC BY-SA 4.0 |
| 2310.12036v2 | IPO / PsiPO | CC BY-NC-SA 4.0 |
| 2310.16944v1 | Zephyr | CC BY 4.0 |
| 2311.09528v1 | HelpSteer | arXiv nonexclusive-distrib 1.0 |
| 2312.00886v4 | Nash Learning from Human Feedback | CC BY 4.0 |
| 2401.01335v3 | SPIN | arXiv nonexclusive-distrib 1.0 |
| 2401.10020v3 | Self-Rewarding Language Models | arXiv nonexclusive-distrib 1.0 |
| 2401.08417v4 | CPO | arXiv nonexclusive-distrib 1.0 |
| 2402.01306v5 | KTO | CC BY-SA 4.0 |
| 2403.07691v2 | ORPO | arXiv nonexclusive-distrib 1.0 |
| 2403.13787v2 | RewardBench | CC BY 4.0 |
| 2403.19159v2 | Disentangling Length from Quality in DPO | arXiv nonexclusive-distrib 1.0 |
| 2304.05302v3 | RRHF | arXiv nonexclusive-distrib 1.0 |
| 2304.06767v4 | RAFT | arXiv nonexclusive-distrib 1.0 |
| 2404.10719v3 | Is DPO Superior to PPO for LLM Alignment? | arXiv nonexclusive-distrib 1.0 |
| 2405.00675v5 | SPPO | arXiv nonexclusive-distrib 1.0 |
| 2405.14734v3 | SimPO | arXiv nonexclusive-distrib 1.0 |

Verification depth: arXiv abstracts and metadata were retrieved for all 32 papers. HTML full texts were retrieved and keyword-checked for DPO, IPO, KTO, ORPO, SimPO, CPO, SLiC-HF, RRHF, SPIN, SPPO, and NLHF to confirm objective and method descriptions; the remaining claims rest on abstracts and arXiv metadata. No paper text, upstream code, dataset, or model artifact is vendored.

## Secondary or unverified items

- All numerical results in the README are author-reported and were not independently reproduced for this note. Cross-paper comparisons are labelled comparisons, not controlled findings.
- HelpSteer's CC-BY-4.0 dataset license is stated in its paper abstract; the dataset itself was not downloaded or re-checked.
- UltraFeedback's dataset size (over 1 million GPT-4 feedback items for 250k conversations) is author-reported from the abstract.
- RewardBench's composition and findings are author-reported from the abstract; the leaderboard was not queried.
- LLM-as-judge agreement (over 80%) is author-reported from the Zheng et al. abstract and is not an independent measurement.
- The claim that PPO surpasses DPO in all tested cases is from the Xu et al. abstract; the full experimental tables were not re-analyzed.
- The separate `rlvr-grpo` topic was not present in the checked tree at commit 21aa420; the boundary statement names it as a sibling topic without linking to a folder.

## Rights, per artifact

- This note's prose (`README.md` and `PROVENANCE.md`): original work contributed under the repository's MITNC-1.0 license.
- Cited papers: remain under the arXiv licenses listed in the table above; they are linked, not redistributed, and are not relicensed by MITNC-1.0. The IPO paper is CC BY-NC-SA 4.0 and KTO and UltraFeedback are CC BY-SA 4.0, so any future reuse of their text or figures must preserve those terms.
- HelpSteer dataset: CC-BY-4.0 as stated in the paper; not vendored.
- No upstream code, prompts, datasets, weights, checkpoints, figures, logs, or benchmark tasks are included in this folder.

## Verification limits

- No cited result was independently replicated for this note.
- Many claims rest on abstracts only; full texts were keyword-checked for eleven papers as recorded above, not read line by line.
- arXiv versions and license links are point-in-time records from 2026-12-20; later versions may change content or license.
- Cross-paper comparisons differ in base model, preference data, tuning budget, sampling policy, and evaluation suite, so algorithm rankings are not isolated.
- The PPO-versus-DPO disagreement and the relative ranking of DPO variants remain unresolved in this collection.
- Evaluation metrics such as AlpacaEval 2, MT-Bench, Arena-Hard, and Chatbot Arena were not re-run; their biases are reported as described by the cited papers.

## Contribution rights and reuse

- **Maintainer authorization (2026-12-20):** this submission is authorized by its author, the Intelligence Archive swarm maintainer, the archive operator recorded in this repository's `dense-to-moe` note as `CroudGoat` on GitHub and `CloudGoat` on Hugging Face (the same person), for contribution under the archive's MITNC-1.0 license. The note's prose was drafted by the swarm's writer stage under that maintainer's authorization.
- **Scope:** this contribution is original prose (`README.md`, this file) written by the author. No upstream source code, datasets, weights, checkpoints, or model artifacts are vendored; papers are linked, not redistributed here.
- **Upstream rights:** linked papers and datasets remain under their original licenses and are not relicensed by MITNC-1.0. arXiv open access is not treated as a reuse license. Per-paper license metadata is recorded above as displayed on arXiv on 2026-12-20, not as a legal clearance.
- **Attribution:** preserve the source links, version pins, and license notices in this file and in the linked upstream materials.
- **Verification limits:** cited numbers are the original authors' reported results under differing conditions, not independently replicated; many claims rest on abstracts only; the PPO-versus-DPO comparison and DPO-variant rankings are cross-study comparisons. These limits are stated in the README and above rather than hidden.
