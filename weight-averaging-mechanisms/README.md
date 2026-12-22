# Why weight averaging works—and when it fails

*Original synthesis for the Intelligence Archive, 2026-12-22. No upstream code, data, weights, or model artifacts are vendored. See [PROVENANCE.md](PROVENANCE.md) for exact versions, licenses, and verification limits.*

The two companion notes describe *what* works for [checkpoint merging during pretraining](https://github.com/empero-org/intelligence-archive/tree/main/pretraining-checkpoint-merging) and [cross-run merging](https://github.com/empero-org/intelligence-archive/tree/main/merging-pretraining-runs). This note is about *why* averaging checkpoints helps, and under what conditions it silently hurts. The main mechanisms in the 2025–2026 literature are: variance reduction under a locally quadratic loss, suppression of high-curvature oscillation onto a low-dimensional “river” direction, a bias–variance trade-off between temporal lag and spatial noise, and a schedule–estimator interaction where the act of averaging changes which terminal learning-rate schedule is optimal. The main failure modes are: averaging can dilute or erase branch-exclusive knowledge, overtraining changes which merge method wins, and validation-based checkpoint/coefficient selection can make gains look larger than they are.

## 1. Local quadratic bias–variance: averaging as variance reduction

The most common explanation is a second-order expansion around an optimum. For checkpoints `theta_i` with deviations `delta_i = theta_i - theta*`, a positive-definite Hessian `H` gives

```text
L(theta_i) ≈ L(theta*) + (1/2) delta_i^T H delta_i
L(mean(theta_i)) ≈ L(theta*) + (1/2) (mean(delta_i))^T H (mean(delta_i))
```

Expanding the merged quadratic term separates diagonal terms `delta_i^T H delta_i` from cross terms `delta_i^T H delta_j`. Averaging beats the average loss of the individual checkpoints when the off-diagonal terms are sufficiently negative—i.e. when checkpoints explore complementary directions in the curvature geometry. This is the argument in the PMA paper (Li et al., [arXiv:2505.12082v3](https://arxiv.org/abs/2505.12082v3)); it also explains why averaging can be better than picking the best-looking single checkpoint without being a magical source of new information.

The same structure appears in cross-run analyses:

- **Mix Merge** (Liu et al., [arXiv:2612.34421v1](https://arxiv.org/abs/2612.34421v1)) separates a checkpoint into a shared mean, a persistent run-specific deviation `u_r` (data-mixture deviation), and a within-run fluctuation `v_{r,t}`. Single-run averaging can only reduce the `v` term; averaging across mixtures can also reduce the `u` term. Under a local quadratic model, balanced per-run weights minimize the sum of squared run weights, which is why equal weighting is the variance-optimal default in the symmetric case and why returns diminish as `1/R`.
- **Trajectory Soup** (Huang et al., [arXiv:2609.37169v1](https://arxiv.org/abs/2609.37169v1)) separates within-trajectory variance `V_intra`, persistent branch variance `V_inter`, and selection bias `B_soup(K)`. The error is `B_soup(K) + V_intra/(N*K_eff(K)) + V_inter/N`: intra-trajectory averaging reduces `V_intra` through `K_eff(K)`, while inter-trajectory averaging reduces both `V_intra` and `V_inter` through the factor `N`; checkpoint selection reduces variance but adds bias. The predicted finite optimal checkpoint count follows from that tension.

**What it does not say.** The quadratic model is local. It does not guarantee that a large displacement stays in the basin, does not predict downstream task ordering, and does not justify averaging checkpoints from early training or from unrelated mixtures. It also does not say the average is always better than every individual checkpoint; it says the average can be better than the *mean* of the individuals when their errors are favorably correlated under curvature.

## 2. Rank-1 geometry: averaging as a low-pass filter on the trajectory

Extra-Merge (Zhou et al., [arXiv:2605.26484v1](https://arxiv.org/abs/2605.26484v1)) offers a different, trajectory-level picture. Along late-stage pretraining, raw consecutive checkpoints oscillate sharply, and interpolation between them shows a convex basin. After averaging a window of checkpoints, the merged points lie on a nearly one-dimensional manifold: across GPT-2 and LLaMA models from 124M to 2B, the first principal component of merged checkpoints explains **more than 94% of the variance**, and projection onto that component is nearly monotone.

The paper interprets this through a “river-valley” landscape: raw optimization steps bounce across high-curvature valley walls, while averaging is a geometric low-pass filter that cancels orthogonal oscillations and exposes the low-curvature descent direction. Extra-Merge estimates that direction with PCA over a sliding window of merged checkpoints (`K=4` in the reported experiments), orients it along temporal progress, and extrapolates beyond the latest merged point with a greedy line search (`alpha=0.1` default) that stops when validation loss stops improving. The reported average downstream gain on Pythia-12B is **+0.59** over the raw checkpoint and **+0.40** over the best PMA baseline on four reasoning benchmarks; the validation-loss improvements hold across GPT-2 and LLaMA scales and also under Muon.

**Caveats.** The extrapolation is validated on held-out data, so it is not purely training-free in the sense of needing no evaluation set. Moving beyond the convex hull of observed checkpoints can leave the region where the local model is trustworthy. The rank-1 observation is empirical for late-stage trajectories and the paper's models; it is not a theorem that every pretraining trajectory collapses to one dimension. And a lower validation loss along the extrapolation line does not automatically imply better downstream behavior.

## 3. Reconstruction limits: what can a saved checkpoint history actually recover?

QAM (Wang et al., [arXiv:2609.35168v1](https://arxiv.org/abs/2609.35168v1)) asks a sharper theoretical question: given a saved history of checkpoints from a constant-LR run, what sequential update behavior can a convex combination reconstruct? It defines a sequential reference that re-applies the recorded update strengths at the current state, and characterizes all convex merges that agree with that reference through second order under a common local transition model. Two checkpoint-index moments are necessary and sufficient:

```text
E_p[I] = A_W,    E_p[binom(I, 2)] = B_W
```

where `p` is the coefficient vector over checkpoint indices and `A_W`, `B_W` are determined by the desired update-strength profile. QAM realizes the second-order-consistent member by using the distribution of a sum of independent Bernoulli variables with the prescribed update strengths; its coefficient-generating polynomial is

```text
Q_W(t) = product_j (1 - W_j + W_j t) = sum_i q_i t^i
theta_QAM = sum_i q_i theta_i
```

which can be computed with `O(k^2)` scalar operations and `O(k)` working memory. The paper also proves an information limit: for nondegenerate profiles, no algorithm using only a fixed-length gradient-descent checkpoint history can uniformly achieve `o(h^3)` endpoint error on the stated smooth strongly convex class, and QAM attains a matching `O(h^3)` bound. The theory is about reconstructing a reference endpoint, not about directly maximizing downstream accuracy.

Empirically, QAM is mixed at short windows and more favorable at intermediate and long windows on two public trajectories (SmolLM3-3B and OpenEuroLLM-Prelude-9B; 15 tasks). A matched-moment GSM8K diagnostic changes the full coefficient vector while holding the first two index moments fixed and shows different scores. In other words, **second-order consistency is a principled design rule, but it does not determine downstream quality**. The paper is also explicit that sparse Adam histories are a design heuristic, that no matched WSD baseline was trained for comparison, and that task-wise maxima are retrospective rather than one model's simultaneous scores.

The broader lesson: checkpoints record states, but not the counterfactual updates that a different schedule would have taken. Any claim that a merge “reconstructs the annealed endpoint” should state what reference dynamics and loss class it is using.

## 4. Lag–noise decomposition: averaging trades progress for robustness

The pretraining-to-quantization paper (Wang et al., [arXiv:2610.05329v1](https://arxiv.org/abs/2610.05329v1)) gives a decomposition that is useful beyond quantization. Write the weight at step `t` as a latent mean state plus a stochastic fluctuation:

```text
theta_t = mu_t + epsilon_t
```

For an averaging kernel `w_d` over the last `M` checkpoints, the averaged model's deviation from the idealized final mean decomposes into

```text
sum_d w_d mu_{T-d} - mu_T        (temporal lag, genuine progress sacrificed)
+ sum_d w_d epsilon_{T-d}         (spatial noise, stochastic fluctuation suppressed)
```

Temporal lag captures the training progress that averaging throws away; spatial noise is the fluctuation that averaging suppresses and that can make the model more robust to perturbations such as quantization. The kernel family **LNWA** traces a Pareto frontier between the two. The paper's theory and experiments on 125M–1.3B models predict that the preferred balance depends on quantization precision: lower precision is more sensitive to perturbations and favors less spatial noise (more averaging), while higher precision favors less temporal lag (more weight on recent checkpoints). The observed ranking reversal between linearly weighted WMA and uniformly weighted LAWA on OPT-125M between 4-bit and 2-bit PTQ is the motivating example.

This framework is useful for explaining why “the best averaging window” is not universal: the objective is not just validation loss at full precision, but the robustness–progress trade-off at the deployment precision.

## 5. Schedule–estimator interaction: averaging changes the optimal terminal LR

Terminal Shrinkage Averaging (Ousherovitch and Wang, [arXiv:2609.25482v1](https://arxiv.org/abs/2609.25482v1)) makes a point that is easy to miss: the learning-rate schedule generates a trajectory, but the *estimator* decides which model is returned. If the returned model is an average, then the schedule that is optimal for the raw final iterate need not be optimal for the average. TSA interpolates between the raw final iterate and the uniform average of the last `K` checkpoints with a single shrinkage coefficient `alpha` (raw final iterate at `alpha=0`, full LAWA at `alpha=1`).

Under a local quadratic model, the surrogate risk is quadratic in `alpha`; the risk separates mean displacement from variance reduction, so the optimum can be interior. In controlled depth-12 NanoChat runs, the best tested shrinkage was interior: at the 5% terminal LR floor, `alpha=0.40` improved BPB by **0.000794 ± 0.000087** over the raw iterate, and the predeclared `alpha=0.55` improved it by **0.000711 ± 0.000098**, while full uniform LAWA was worse than the raw iterate by **0.000734 ± 0.000172**. Raising the terminal LR floor from 5% to 15% *worsened* the raw final iterate but *improved* TSA; the interaction reproduced under pure AdamW, so it is not specific to NanoChat's Muon+AdamW setup. At depth 22, the combined intervention improved validation BPB over the matched baseline in all three paired repetitions and produced one qualifying NanoChat time-to-GPT-2 run, but only one of three seeds individually exceeded the CORE threshold; the authors explicitly call this preliminary.

The broader implication: **schedule and return estimator should be co-designed**, not optimized separately. A schedule that looks slightly worse under the raw final iterate may be better when the deployed model is an average, and vice versa.

## 6. Training for the model you return: PACE

PACE (Au and Block, [arXiv:2606.25086v2](https://arxiv.org/abs/2606.25086v2)) pushes the schedule–estimator idea into the optimizer itself. If the pipeline returns an EMA of iterates, then the training dynamics should be optimized for the EMA's error, not the live iterate's error. The authors formulate optimizer design for the iterate-average estimator as an optimal-control problem in a continuous-time stochastic quadratic model. The optimal controller pulls the live iterate toward the EMA, and a practical approximation yields PACE: a wrapper around AdamW that, at a chosen update frequency, moves the live weights a clipped per-coordinate step toward their EMA:

```text
u_t = min((1+t)^(-kappa) * eta*c / (sqrt(v_t) + eps), 1) * (theta_EMA,t - theta_t)
```

The pullback strength `c=0` recovers AdamW with EMA; as `c` grows it approaches a one-inner-step Lookahead. The paper proves a convergence guarantee for a stylized version under convex losses and shows the controlled dynamics can strictly improve the limiting squared error of the iterate-average estimator on quadratic problems, by an arbitrarily large factor on some instances. Empirically, PACE improves over AdamW and an EMA of AdamW in SFT of 1–2B SmolLM2/Qwen3/Gemma models and in GPT-2 124M pretraining on FineWeb (2.5B tokens). The main practical cost is an additional copy of model weights; the pullback strength was relatively robust across learning rates and update frequencies in the reported sweeps, but it is still a new hyperparameter.

## 7. Failure modes and counterevidence

### Exclusive knowledge can be silently dropped

Tian ([arXiv:2612.30467v1](https://arxiv.org/abs/2612.30467v1)) studies fine-tuned language-model merging, not pretraining checkpoints, but the result is a sharp warning for anyone reasoning about “shared vs branch-specific” capabilities. In a merged Llama-3-8B checkpoint, aggregate accuracy on candidate-strip evaluation can beat both parents while **33–49% of parent-exclusive items are lost**. In the controlled MergeWorld environment with exact fact provenance, equal-weight averaging retained only **29–47%** of branch-exclusive facts. The paper reports an allocation law: splitting a fixed per-fact exposure budget equally across branches raised MergeWorld retention from **23–29% to 69–98%**, and raised OLMo-2-1B retention by **+28 to +32 percentage points**. Mechanistic tests attribute the loss to weight dilution and drift interference, with a concave single-branch dose response making split exposure more dilution-resistant.

Caveat: this is a fine-tune/merge setting with branch-exclusive facts. Pretraining checkpoints may not have the same “fact stored in one checkpoint” structure, and the result should not be generalized to all pretraining averaging without a matching experiment. It does show that aggregate accuracy is not a sufficient audit of what averaging kept.

### Training duration changes which merge method wins

Kozodoi et al. ([arXiv:2607.11997v2](https://arxiv.org/abs/2607.11997v2)) study fine-tuned experts on Qwen 3.5 0.8B/2B/4B across five domains. They find that simple averaging peaks with undertrained experts and degrades sharply with overfitting, while sparsification-based methods (TIES, DARE+TIES) achieve their best performance well past the validation optimum; Task Arithmetic and Greedy Soup sit in between. Their bias–variance–covariance explanation is that overfitted experts provide more diverse updates, which helps methods with interference resolution, analogous to using deeper trees in a random forest. Again this is a fine-tune setting, but it warns against assuming a fixed “merge at the best validation checkpoint” rule across methods.

### Averaging is not a free replacement for a learning-rate schedule

- The AlgoPerf benchmark study (Ajroldi et al., [arXiv:2502.06761v3](https://arxiv.org/abs/2502.06761v3)) finds that averaging accelerates training and mildly improves generalization across seven workloads, but combining averaging with learning-rate annealing was best; averaging did not fully replace LR schedules in the variants tested.
- WSM (Tian et al., [arXiv:2507.17634v2](https://arxiv.org/abs/2507.17634v2)) finds that merging and decay are not complementary in its setups: neither merge-then-decay nor decay-then-merge improved over either alone. Its MoE result also had a trade-off between better load balance and slightly worse language-modeling loss.
- Anytime Pretraining (Meterez et al., [arXiv:2602.03702v2](https://arxiv.org/abs/2602.03702v2)) shows horizon-free schedules can track cosine closely at 150M/300M scale, but the hyperparameter selection point (around 4× Chinchilla) is heuristic, and the empirical scope is AdamW without weight decay.

### Other empirical boundaries

- **Early and distant checkpoints can hurt.** The Bayesian-optimization study (Liu et al., [arXiv:2403.19390v2](https://arxiv.org/abs/2403.19390v2)) found that merging 220B/440B Baichuan2 checkpoints failed to beat the 440B checkpoint and that wide separations could degrade sharply.
- **Short windows are mixed.** QAM wins fewer comparisons at short windows; Extra-Merge needs a long enough merged window for the rank-1 structure to be stable.
- **Precision changes the ranking.** The PTQ study found the relative ordering of averaging kernels can reverse between 4-bit and 2-bit quantization.
- **Selection can flatter the result.** Extra-Merge, TSA, Mix Merge, and Trajectory Soup use validation data for checkpoint/weight selection. Reported gains on the selection set are optimistic relative to a separate test set, and small gains may vanish under seed variation. QAM does not use validation data for selection, but reports retrospective task-wise maxima; that is a different selection caveat.
- **Theory is local.** Positive-definite Hessian expansions and local quadratic models explain variance reduction and interior optima, but not global basin membership, downstream task ordering, or frontier-scale behavior.

## Open questions

1. When does the local quadratic prediction fail at scale—especially for 100B+ MoE models over trillions of tokens, where only a few studies exist?
2. How should checkpoint selection and coefficient choice be regularized to avoid validation-set overfitting while keeping evaluation cost manageable?
3. Can the lag–noise or rank-1 geometry be predicted from training statistics before running a merge?
4. What is the right analogue of “branch-exclusive knowledge” for pretraining checkpoints, and how can retention be audited without facts with exact provenance?
5. Can output estimators and schedules be co-designed systematically rather than by small grid searches?
6. How do optimizer states, EMA buffers, mixed precision, and accumulation order change the effective kernel and the measured gains?

## Practical implications

- Treat checkpoint merging as **variance reduction under curvature**, not as a way to create new capabilities. Measure whether the merged model improves on the *average* and on the *best* checkpoint under the same evaluation.
- Match the kernel to the deployment objective: validation loss, downstream accuracy, and low-precision robustness can prefer different amounts of averaging.
- If you average, re-tune the terminal LR/cooldown and consider PACE-style estimator-aware training.
- Always report a separate test set when validation data is used for selection; report seed variance for small effects.
- When merging different branches or experts, audit branch-specific behavior, not just the aggregate score.
- Do not generalize fine-tune-only cautions (exclusive-fact loss, overtraining duration effects) to pretraining checkpoints without evidence; label the regime.

## Related notes

- [Checkpoint merging during pretraining](https://github.com/empero-org/intelligence-archive/tree/main/pretraining-checkpoint-merging)
- [Merging across pretraining runs](https://github.com/empero-org/intelligence-archive/tree/main/merging-pretraining-runs)
- [Model merging](../model-merging/README.md)
- [DiLoCo family](https://github.com/empero-org/intelligence-archive/tree/main/diloco-family)
- [Decentralized and federated training](https://github.com/empero-org/intelligence-archive/tree/main/decentralized-federated-pretraining)

## Attribution

Cite the individual papers using the arXiv versions recorded in [PROVENANCE.md](PROVENANCE.md). This note is original synthesis and commentary; it does not relicense any paper, code, data, or model.
