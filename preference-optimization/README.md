# Preference Optimization: reward models, PPO-based RLHF, and direct preference methods

*Original synthesis for the Intelligence Archive, 2026-12-20. No upstream code, weights, datasets, or model artifacts are vendored; papers are linked, not redistributed. See `PROVENANCE.md` for sources, licenses, and verification limits.*

Preference optimization is the post-training stage that adjusts a pretrained or supervised-fine-tuned language model so that its outputs match preferences over responses. The canonical pipeline learns a scalar reward model from pairwise comparisons and optimizes the policy against it with online reinforcement learning, usually PPO with a KL penalty to a reference policy. A second family skips the explicit reward model and the sampling loop, fitting the policy directly to preference pairs with a classification-style loss, as in DPO and its variants. This note maps both families, the reward-model and AI-feedback infrastructure they depend on, and the evaluation choices that decide whether a reported win is real.

The central proposition is that the choice between reward-model RL and direct preference losses is a data-and-budget decision rather than a settled algorithmic ranking. The reward-model route can use fresh on-policy samples and a dense scalar signal, but it pays for reward-model training, sampling, and a second model in memory, and it is exposed to reward overoptimization. Direct methods are simpler and cheaper, but they learn from a fixed offline preference set, inherit its length and style biases, and can displace probability mass away from the reference policy in ways that are hard to see without careful evaluation. RLAIF and constitutional methods replace some human labels with model labels; they inherit the judge's biases and self-preference. All numerical results below are author-reported and were not independently reproduced for this note unless stated otherwise.

## Boundary with existing archive material

Checked 2026-12-20 against the repository at commit 21aa420. No folder named `preference-optimization`, `rlhf`, `dpo`, `ppo`, or `reward-modeling` exists, and no mirrored `pretrain-index` entry covers preference optimization. The nearest archive topics are stated here and not re-argued:

- The separate `rlvr-grpo` topic covers RL with verifiable rewards, GRPO, and reasoning RL; this note stops at learned preference rewards and does not cover verifiable-reward reasoning RL.
- [pivotrl](../pivotrl/README.md) covers turn-level agentic RL from SFT trajectories with verifier rewards; this note does not cover agentic RL.
- [rl-task-generation](../rl-task-generation/README.md) covers verifiable-reward RL task generation and synthetic task generation; this note treats preference data construction only as an input to preference optimization.
- [energy-based-fine-tuning](../energy-based-fine-tuning/README.md) covers EBFT feature-matching fine-tuning with on-policy rollouts; this note does not cover energy-based fine-tuning.
- [refusal-removal-methods](../refusal-removal-methods/README.md) covers inference-time and weight-level refusal removal; this note mentions refusal behavior only as an evaluation dimension of preference optimization.
- [agentic-environments](../agentic-environments/README.md) covers agent environments and verifiable rewards; [latent-feedback](../latent-feedback/README.md) covers latent recurrent feedback and explicitly distinguishes itself from RLHF/RLAIF; [classic-energy-based-models](../classic-energy-based-models/README.md) covers sequence-level energy-based models and distinguishes scoring and reranking from preference and reward modeling.

## Method map

| Family | Core idea | Representative source | Qualification |
| --- | --- | --- | --- |
| Preference modeling and reward models | Fit a scalar reward to pairwise comparisons, usually under a Bradley-Terry likelihood, then use it as a reward signal | Christiano et al., arXiv:1706.03741v4; Stiennon et al., arXiv:2009.01325v3 | Reward-model quality is bounded by the comparison data and by the policy's sampling distribution; optimizing the proxy too hard degrades the true objective (Gao et al., arXiv:2210.10760v1) |
| PPO-based RLHF | SFT, then reward model, then PPO against the reward model with a KL penalty to the reference policy | Ouyang et al., arXiv:2203.02155v1; Bai et al., arXiv:2204.05862v1 | Requires sampling and several models in memory; stability depends on policy constraints and tuning (Zheng et al., arXiv:2307.04964v2) |
| DPO | Reparameterize the KL-regularized RLHF objective so the optimal policy defines the reward; fit the policy with a binary classification loss on preference pairs | Rafailov et al., arXiv:2305.18290v3 | No reward model and no sampling during training; offline data distribution and length bias matter (Razin et al., arXiv:2403.19159v2) |
| IPO / PsiPO | General pairwise objective that bypasses both pointwise-reward and reward-model generalization assumptions; identity mapping gives a squared-loss variant | Azar et al., arXiv:2310.12036v2 | Theoretical analysis and illustrative examples; not a large-scale benchmark sweep |
| KTO | Optimize a prospect-theory utility from binary desirable/undesirable labels instead of paired preferences | Ethayarajh et al., arXiv:2402.01306v5 | Reports matching or exceeding preference-based methods at 1B-30B; binary labels still need a labeling policy |
| ORPO | Monolithic reference-free objective that adds an odds-ratio penalty to the SFT loss | Hong et al., arXiv:2403.07691v2 | Evaluated from 125M to 7B; reference-free but still needs paired preference data |
| SimPO | Reference-free implicit reward using average log probability, plus a target reward margin | Meng et al., arXiv:2405.14734v3 | Reports large gains over DPO on chat benchmarks; length-normalized reward is a design choice, not a guarantee against length effects |
| CPO | Approximate DPO with a uniform reference model and add a behavior-cloning regularizer | Xu et al., arXiv:2401.08417v4 | Machine-translation setting with 22K parallel sentences and 0.1% tuned parameters; not a general chat benchmark |
| SLiC-HF and RRHF | Learn from preferences with sequence-likelihood calibration or ranking losses over log probabilities, without an RL loop | Zhao et al., arXiv:2305.10425v1; Yuan et al., arXiv:2304.05302v3 | Competitive with PPO in their settings; RRHF performance is tied to sampling quality |
| RAFT | Use a reward model to rank samples, keep the high-quality ones, and fine-tune on them | Dong et al., arXiv:2304.06767v4 | Reward-ranked SFT, not an RL policy-gradient method; depends on reward-model quality |
| SPIN, SPPO, NLHF | Self-play or game-theoretic preference optimization toward a target or Nash equilibrium | Chen et al., arXiv:2401.01335v3; Wu et al., arXiv:2405.00675v5; Munos et al., arXiv:2312.00886v4 | Different assumptions: SPIN uses self-generated vs human data; SPPO uses a preference model; NLHF uses a pairwise preference model and Nash-MD |
| RLAIF and Constitutional AI | Replace or supplement human preference labels with model-generated labels, optionally guided by written principles | Bai et al., arXiv:2212.08073v1; Lee et al., arXiv:2309.00267v3 | Comparable to RLHF in reported settings; inherits judge bias and self-preference |
| Self-rewarding and AI-feedback data | Use an LLM as judge to score or rank outputs, then train with iterative DPO or reward-ranked SFT | Yuan et al., arXiv:2401.10020v3; Cui et al., arXiv:2310.01377v2; Tunstall et al., arXiv:2310.16944v1 | Iterative loops can amplify judge bias; data scale and diversity are reported as key factors |
| Reward-model and judge evaluation | Benchmark reward models on prompt-chosen-rejected trios; measure LLM judges against human preferences | Lambert et al., arXiv:2403.13787v2; Zheng et al., arXiv:2306.05685v4 | RewardBench covers chat, reasoning, and safety; LLM judges show position, verbosity, and self-enhancement biases |

## Mechanism: preference data, reward models, and the two optimization routes

### 1. Preference data and reward models

The shared input to both routes is a preference signal. In the pairwise form, an annotator or judge sees a prompt and two responses and states which is better. A reward model r_phi(x, y) is then fit under a Bradley-Terry likelihood,

```text
P(y_w > y_l | x) = sigma(r_phi(x, y_w) - r_phi(x, y_l)),
```

where y_w and y_l are the preferred and dispreferred responses. The reward model is a proxy for the preference distribution, not the preference distribution itself, and every downstream method inherits its errors.

Christiano et al. (arXiv:1706.03741v4) introduced the modern preference-based RL recipe: humans compare pairs of trajectory segments, a reward model is fit to those comparisons, and the policy is optimized against the learned reward. They report solving Atari and simulated locomotion tasks with feedback on less than 1% of the agent's interactions and training novel behaviors with about an hour of human time (author-reported, not independently reproduced).

Ziegler et al. (arXiv:1909.08593v2) applied the recipe to language: stylistic continuation with 5,000 human comparisons and summarization with 60,000 comparisons. Their summarization models copied whole sentences from the input and skipped preamble, and the authors note the models may be exploiting labeler heuristics (author-reported).

Stiennon et al. (arXiv:2009.01325v3) collected a large human comparison dataset for summarization, trained a reward model, and fine-tuned a policy with RL. They report that the resulting models outperform human reference summaries and much larger supervised models, and that the reward model generalizes to a new dataset (author-reported).

InstructGPT (Ouyang et al., arXiv:2203.02155v1) formalized the three-stage pipeline of supervised demonstrations, human rankings, and RLHF. The 1.3B InstructGPT model was preferred to the 175B GPT-3 on their prompt distribution despite 100x fewer parameters (author-reported).

Anthropic's helpful and harmless assistant (Bai et al., arXiv:2204.05862v1) reported that alignment training improved almost all NLP evaluations and identified a roughly linear relation between the RL reward and the square root of the KL divergence from the initialization (author-reported).

Reward-model overoptimization is the main failure mode of the reward-model route. Gao et al. (arXiv:2210.10760v1) used a fixed gold reward model as a synthetic human and trained proxy reward models. They report that the gold score follows a different functional form under RL versus best-of-n sampling, that the coefficients scale smoothly with reward-model parameters, and that the KL penalty coefficient matters (author-reported).

Reward-model evaluation is its own problem. RewardBench (Lambert et al., arXiv:2403.13787v2) provides prompt-chosen-rejected trios across chat, reasoning, and safety, and evaluates both classifier reward models and DPO implicit rewards. It reports findings on refusal propensity, reasoning limitations, and instruction-following shortcomings (author-reported).

LLM-as-judge supplies much of the scalable preference data used later. Zheng et al. (arXiv:2306.05685v4) report that strong LLM judges such as GPT-4 can match both controlled and crowdsourced human preferences with over 80% agreement, the same level as human-human agreement, while documenting position, verbosity, and self-enhancement biases (author-reported).

Preference datasets vary in what they annotate. HelpSteer (Wang et al., arXiv:2311.09528v1) has 37k samples annotated for correctness, coherence, complexity, verbosity, and overall helpfulness, released under CC-BY-4.0 as stated in the paper. UltraFeedback (Cui et al., arXiv:2310.01377v2) reports over 1 million GPT-4 feedback items for 250k user-assistant conversations (author-reported).

### 2. PPO-based RLHF

PPO (Schulman et al., arXiv:1707.06347v2) is a policy-gradient method with a clipped surrogate objective that allows multiple epochs of minibatch updates. The paper reports benefits similar to trust-region methods with simpler implementation (author-reported). In RLHF, PPO is usually run on token-level actions with a per-token KL penalty to the SFT reference policy.

Zheng et al. (arXiv:2307.04964v2) dissect PPO in RLHF and identify policy constraints as the key factor for effective implementation. They propose PPO-max to improve stability (author-reported).

The PPO-versus-DPO debate is the clearest disagreement in this literature. Xu et al. (arXiv:2404.10719v3) argue that DPO has fundamental limitations and report that PPO surpasses other alignment methods in all their tested cases, including code generation (author-reported). This is a direct counterpoint to DPO's original claim of matching or exceeding PPO on sentiment, summarization, and single-turn dialogue (Rafailov et al., arXiv:2305.18290v3). The two results use different base models, data, tuning budgets, and evaluation suites, so they do not isolate the algorithm as the cause.

AlpacaFarm (Dubois et al., arXiv:2305.14387v4) provides reference implementations for PPO, DPO, best-of-n, and expert iteration. It reports simulated feedback 50x cheaper than crowdworkers with high agreement, rankings from simulated feedback that match rankings from 10k pairs of real human feedback, and a +10% win-rate improvement for its reference PPO implementation against Davinci003 (author-reported).

Casper et al. (arXiv:2307.15217v2) survey open problems and limitations of RLHF, including human feedback quality and coverage, reward hacking, and evaluation difficulties, and propose auditing and disclosure standards (author-reported).

### 3. Direct preference optimization and its variants

DPO (Rafailov et al., arXiv:2305.18290v3) starts from the KL-regularized RLHF objective, writes the optimal policy in closed form, and rearranges it to express the reward as beta * log(pi_theta(y|x) / pi_ref(y|x)) plus a prompt-dependent term that cancels in the Bradley-Terry difference. The resulting loss is a binary classification over preference pairs:

```text
L_DPO = -E_{(x, y_w, y_l)} [ log sigma(
    beta * log(pi_theta(y_w|x) / pi_ref(y_w|x))
  - beta * log(pi_theta(y_l|x) / pi_ref(y_l|x))
) ]
```

The paper reports that DPO matches or improves on PPO-based RLHF for sentiment control, summarization, and single-turn dialogue while being simpler to implement and train (author-reported).

IPO (Azar et al., arXiv:2310.12036v2) derives a general objective, PsiPO, in terms of pairwise preferences that bypasses both the pointwise-reward assumption and the reward-model generalization assumption. DPO is a special case with Psi = log, and setting Psi to identity gives IPO, a squared-loss objective with performance guarantees in their analysis. They report that IPO avoids greedy policies and does not exclude actions, and show empirical superiority to DPO on illustrative examples (author-reported).

KTO (Ethayarajh et al., arXiv:2402.01306v5) frames alignment losses as human-aware losses and proposes KTO, which maximizes a Kahneman-Tversky prospect-theory utility from a binary signal of whether an output is desirable, without paired preferences. They report that KTO matches or exceeds preference-based methods at scales from 1B to 30B and argue that no single human-aware loss is universally superior (author-reported).

ORPO (Hong et al., arXiv:2403.07691v2) adds an odds-ratio penalty to the supervised fine-tuning loss, making preference alignment monolithic and reference-free. They report up to 12.20% on AlpacaEval 2.0, 66.19% on IFEval (instruction-level loose), and 7.32 on MT-Bench for models from 125M to 7B (author-reported).

SimPO (Meng et al., arXiv:2405.14734v3) uses the average log probability of a sequence as the implicit reward, removes the reference model, and adds a target reward margin. They report gains over DPO of up to 6.4 points on AlpacaEval 2 and 7.5 points on Arena-Hard, and a top Gemma-2-9B-it model at 72.4% length-controlled win rate on AlpacaEval 2 and 59.1% on Arena-Hard (author-reported).

CPO (Xu et al., arXiv:2401.08417v4) approximates DPO with a uniform reference model and adds a behavior-cloning regularizer. Applied to ALMA with 22K parallel sentences and 0.1% tuned parameters, they report that ALMA-R matches or exceeds WMT competition winners and GPT-4 on WMT'21, WMT'22, and WMT'23 (author-reported).

SLiC-HF and RRHF replace the RL loop with calibration or ranking losses. Zhao et al. (arXiv:2305.10425v1) use sequence-likelihood calibration with human feedback and report a competitive alternative to PPO on TL;DR summarization with simpler tuning. Yuan et al. (arXiv:2304.05302v3) rank responses by log conditional probabilities and report comparable alignment performance to PPO on the Helpful and Harmless dataset, with performance tied to sampling quality (author-reported).

RAFT (Dong et al., arXiv:2304.06767v4) uses a reward model to rank samples, keeps high-quality samples, and fine-tunes on them. They report improvements in reward and automated metrics for language models and diffusion models (author-reported).

Self-play and game-theoretic methods change the data source or the equilibrium target. SPIN (Chen et al., arXiv:2401.01335v3) trains the model to distinguish its own generations from human-annotated data and reports outperforming DPO with extra GPT-4 preference data. SPPO (Wu et al., arXiv:2405.00675v5) treats alignment as a constant-sum two-player game and reports a 28.53% length-controlled win rate against GPT-4-Turbo on AlpacaEval 2.0 from Mistral-7B-Instruct-v0.2 using 60k prompts and a 0.4B PairRM preference model, and 38.77% from Llama-3-8B-Instruct. NLHF (Munos et al., arXiv:2312.00886v4) learns a pairwise preference model and targets its Nash equilibrium with Nash-MD (author-reported).

Length bias is a recurring failure of direct methods. Razin et al. (arXiv:2403.19159v2) show that DPO exploits response length and link it to out-of-distribution bootstrapping. They propose a regularization that prevents length exploitation and report up to 20% improvement in win rates when controlling for length (author-reported).

### 4. RLAIF and constitutional methods

Constitutional AI (Bai et al., arXiv:2212.08073v1) has a supervised phase in which the model critiques and revises its own outputs against a list of principles, and an RL phase in which a model compares pairs of outputs and a preference model is trained on those AI preferences. The paper reports a harmless but non-evasive assistant trained with far fewer human labels (author-reported).

Lee et al. (arXiv:2309.00267v3) report that RLAIF achieves comparable performance to RLHF on summarization, helpful dialogue, and harmless dialogue. They also report that an AI labeler the same size as the policy or the same checkpoint can still outperform a supervised baseline, and that direct-RLAIF, which gets rewards from an off-the-shelf LLM during RL without training a reward model, achieves superior performance to canonical RLAIF (author-reported).

UltraFeedback (Cui et al., arXiv:2310.01377v2) reports that scale and diversity are key factors for AI feedback and releases over 1 million GPT-4 feedback items for 250k conversations, used for best-of-n and RL alignment (author-reported).

Self-Rewarding Language Models (Yuan et al., arXiv:2401.10020v3) use the model itself as an LLM-as-judge to provide rewards during iterative DPO. They report that fine-tuning Llama 2 70B over three iterations outperforms Claude 2, Gemini Pro, and GPT-4 0613 on AlpacaEval 2.0 and improves both instruction following and reward quality (author-reported).

Zephyr (Tunstall et al., arXiv:2310.16944v1) applies distilled DPO to AI-feedback-ranked data and reports Zephyr-7B as state of the art on chat benchmarks for 7B models, surpassing Llama2-Chat-70B on MT-Bench without human annotation (author-reported).

### 5. What the evidence supports

| Question | What the cited sources support | What they do not settle |
| --- | --- | --- |
| Is DPO better than PPO? | DPO is simpler and matches or beats PPO in several reported settings; PPO can surpass DPO in others, especially with careful tuning and online sampling | No controlled comparison isolates algorithm from base model, data, compute, and evaluation |
| Are reference-free methods better? | ORPO and SimPO report strong results without a reference model; CPO approximates DPO with a uniform reference | Reference-free losses still depend on data distribution and length normalization |
| Is RLAIF as good as RLHF? | RLAIF reports comparable performance in several tasks; self-rewarding reports strong iterative gains | Judge bias, self-preference, and feedback loops are not fully characterized |
| Is reward-model RL obsolete? | No; PPO-based RLHF remains competitive and can use fresh on-policy samples | Reward overoptimization and compute cost remain open problems |
| What limits all methods? | Preference data quality, length and style bias, evaluation judge bias, and reward hacking | Magnitude and mitigation vary by setting |

### Predictions this account makes

1. No single preference loss will dominate across base models, data budgets, and evaluation protocols; reported rankings will keep flipping with length control, judge choice, and base-model family.
2. Reference-free and offline methods will keep winning on compute-constrained setups, while reward-model plus online RL will keep winning where fresh on-policy exploration and a dense reward signal matter.
3. RLAIF and self-rewarding gains will be bounded by judge bias and self-preference; iterative loops will need an external anchor to avoid amplifying their own errors.
4. Preference-optimization reports that omit length control, judge details, and compute accounting will remain hard to compare across papers.

## Evaluation guidance

A preference-optimization report that others can build on should state:

1. The base model and SFT checkpoint exactly, the preference data source, the number of prompts and pairs, whether labels are human or AI, and the judge model and version when AI labels are used.
2. How preference data were constructed: sampling policy, annotator instructions, inter-annotator agreement, filtering, and decontamination against evaluation prompts.
3. Reward-model architecture, training data, held-out accuracy, and a reward-model benchmark such as RewardBench, plus calibration or reward-distribution diagnostics where available.
4. Optimization details: algorithm, beta or KL coefficient, reference model, sampling temperature, number of rollouts per prompt, epochs, batch size, and total training compute.
5. Response-length statistics and a length-controlled metric such as AlpacaEval 2 length-controlled win rate or a length-matched win rate; raw win rate alone is not enough.
6. Evaluation protocol: judge or human raters, position and verbosity controls, self-enhancement controls, agreement with humans, sample sizes, and confidence intervals.
7. Whether evaluation prompts are held out from training and whether any contamination check was run.
8. Compute and memory accounting: number of models in memory, sampling cost, training tokens, and GPU hours.
9. Safety and refusal behavior separately, because preference optimization can shift refusal rates and helpfulness-harmlessness trade-offs.
10. Variance across seeds or training runs where feasible, so a single-run gain is not presented as a stable effect.

## Limits and open questions

No cited result was independently replicated for this note. Every number is the original authors' reported result under their own settings, and cross-study comparisons above are labelled comparisons, not controlled findings. Many papers were read at abstract level only; full text was read for the DPO, IPO, KTO, ORPO, SimPO, CPO, SLiC-HF, RRHF, SPIN, SPPO, and NLHF papers, as recorded in `PROVENANCE.md`.

The PPO-versus-DPO disagreement is unresolved. The two sides use different base models, preference data, tuning effort, and evaluation suites, and neither isolates the optimizer from those factors. The same confound applies to comparisons among DPO variants: ORPO, SimPO, CPO, KTO, and IPO report gains in different model families, data regimes, and benchmarks, so their relative ranking is not established by cross-paper comparison.

Reward-model overoptimization is measured mainly in synthetic setups where a gold reward model stands in for humans. How the fitted functional forms transfer to real human preferences, multi-objective preferences, and long-horizon tasks is open. Preference heterogeneity and intransitivity are also open: Bradley-Terry reward models assume a scalar utility, while NLHF and SPPO explicitly model preferences as a game or pairwise object.

RLAIF and self-rewarding methods inherit judge biases, including position, verbosity, and self-enhancement biases, and iterative self-training can amplify them. The cited studies report strong results but do not fully characterize feedback loops, model collapse, or the effect of using the same checkpoint as policy and judge.

Evaluation remains the weakest link. AlpacaEval 2, MT-Bench, Arena-Hard, and Chatbot Arena measure different things, LLM judges have documented biases, and length control changes rankings. Safety and refusal behavior are often reported separately or not at all.

Compute accounting is inconsistent across papers: some report GPU hours, some report model counts, and some report only training steps. A fair comparison of reward-model RL and direct methods needs the full cost of data collection, reward-model training, sampling, and policy optimization.

Open questions this note does not resolve include: when online sampling is worth its cost; how to combine verifiable rewards with learned preferences; how to handle multi-objective and personalized preferences; how to make iterative self-training stable; and how preference optimization interacts with refusal behavior and safety tuning.

## References

- Christiano, Leike, Brown, Martic, Legg, Amodei, Deep Reinforcement Learning from Human Preferences, arXiv:1706.03741v4.
- Schulman, Wolski, Dhariwal, Radford, Klimov, Proximal Policy Optimization Algorithms, arXiv:1707.06347v2.
- Ziegler, Stiennon, Wu, Brown, Radford, Amodei, Christiano, Irving, Fine-Tuning Language Models from Human Preferences, arXiv:1909.08593v2.
- Stiennon, Ouyang, Wu, Ziegler, Lowe, Voss, Radford, Amodei, Christiano, Learning to Summarize from Human Feedback, arXiv:2009.01325v3.
- Ouyang et al., Training Language Models to Follow Instructions with Human Feedback (InstructGPT), arXiv:2203.02155v1.
- Bai et al., Training a Helpful and Harmless Assistant with Reinforcement Learning from Human Feedback, arXiv:2204.05862v1.
- Bai et al., Constitutional AI: Harmlessness from AI Feedback, arXiv:2212.08073v1.
- Gao, Schulman, Hilton, Scaling Laws for Reward Model Overoptimization, arXiv:2210.10760v1.
- Rafailov, Sharma, Mitchell, Ermon, Manning, Finn, Direct Preference Optimization: Your Language Model is Secretly a Reward Model, arXiv:2305.18290v3.
- Zhao, Joshi, Liu, Khalman, Saleh, Liu, SLiC-HF: Sequence Likelihood Calibration with Human Feedback, arXiv:2305.10425v1.
- Dubois, Li, Taori, Zhang, Gulrajani, Ba, Guestrin, Liang, Hashimoto, AlpacaFarm: A Simulation Framework for Methods that Learn from Human Feedback, arXiv:2305.14387v4.
- Zheng, Ye, Hu, Shi, Li, Zhang, Wang, Zhou, Huang, Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena, arXiv:2306.05685v4.
- Zheng et al., Secrets of RLHF in Large Language Models Part I: PPO, arXiv:2307.04964v2.
- Casper et al., Open Problems and Fundamental Limitations of Reinforcement Learning from Human Feedback, arXiv:2307.15217v2.
- Lee, Phatale, Mansoor, Lu, Mesnard, Bishop, Carbune, Rastogi, RLAIF vs. RLHF: Scaling Reinforcement Learning from Human Feedback with AI Feedback, arXiv:2309.00267v3.
- Cui et al., UltraFeedback: Boosting Language Models with Scaled AI Feedback, arXiv:2310.01377v2.
- Azar, Rowland, Piot, Guo, Calandriello, Valko, Munos, A General Theoretical Paradigm to Understand Learning from Human Preferences (IPO / PsiPO), arXiv:2310.12036v2.
- Tunstall, Beeching, Lambert, Rajani, Rasul, Belkada, Huang, von Werra, Zephyr: Direct Distillation of LM Alignment, arXiv:2310.16944v1.
- Wang, Mishra, Liu, Liu, Huang, HelpSteer: Multi-attribute Helpfulness Dataset for SteerLM, arXiv:2311.09528v1.
- Munos, Valko, Azar, Piot, Guo, Calandriello, Germain, Rowland, Nash Learning from Human Feedback, arXiv:2312.00886v4.
- Chen, Deng, Yuan, Gu, Self-Play Fine-Tuning Converts Weak Language Models to Strong Language Models (SPIN), arXiv:2401.01335v3.
- Yuan, Pang, Cho, Sukhbaatar, Xu, Weston, Self-Rewarding Language Models, arXiv:2401.10020v3.
- Xu, Fu, Gao, Ye, Liu, Mei, Wang, Yu, Contrastive Preference Optimization: Pushing the Boundaries of LLM Performance in Machine Translation (CPO), arXiv:2401.08417v4.
- Ethayarajh, Xu, Muennighoff, Jurafsky, Kiela, KTO: Model Alignment as Prospect Theoretic Optimization, arXiv:2402.01306v5.
- Hong, Lee, Thorne, ORPO: Monolithic Preference Optimization without Reference Model, arXiv:2403.07691v2.
- Lambert et al., RewardBench: Evaluating Reward Models for Language Modeling, arXiv:2403.13787v2.
- Razin, Malladi, Bhaskar, Arora, Han, Disentangling Length from Quality in Direct Preference Optimization, arXiv:2403.19159v2.
- Yuan, Pang, Cho, Li, Sukhbaatar, Xu, Weston, RRHF: Rank Responses to Align Language Models with Human Feedback without tears, arXiv:2304.05302v3.
- Dong et al., RAFT: Reward rAnked FineTuning for Generative Foundation Model Alignment, arXiv:2304.06767v4.
- Xu et al., Is DPO Superior to PPO for LLM Alignment? A Comprehensive Study, arXiv:2404.10719v3.
- Wu, Sun, Yuan, Ji, Yang, Gu, Self-Play Preference Optimization for Language Model Alignment (SPPO), arXiv:2405.00675v5.
- Meng, Xia, Chen, SimPO: Simple Preference Optimization with a Reference-Free Reward, arXiv:2405.14734v3.
