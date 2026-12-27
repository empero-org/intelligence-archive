# Nesterov Policy Optimization: a moving-anchor mirror-descent objective for off-policy LLM RL

*Original secondary research note for the Intelligence Archive, 2026-12-27. No upstream code, logs, data, figures, or paper text are vendored. Every number below is reported by the authors at the pinned arXiv version and was not independently reproduced; the released code was inspected read-only and not run. See [PROVENANCE.md](PROVENANCE.md) for exact pins, licenses, and verification limits.*

## 1. Source, name, and boundary

The note covers **Nesterov Policy Optimization (NPO)**, by Yuzhong Zhao, Lingjie Jiang, Yilin Jia, Xun Wu, Daixuan Cheng, Tengchao Lv, Zhiliang Peng, Shaohan Huang, Li Dong, Lei Cui, and Furu Wei (Microsoft Research), *Nesterov Policy Optimization*, [arXiv:2612.41057v1](https://arxiv.org/abs/2612.41057v1), submitted 24 December 2026, **CC BY 4.0**. The paper links an official implementation at [callsys/NPO](https://github.com/callsys/NPO), which the authors describe as the training code, evaluation code, experiment settings, and raw logs for every run in the paper.

Three name collisions matter before the method is described:

- The "Nesterov" in NPO is a **lookahead term in the anchor-policy recurrence**. It is not Nesterov-accelerated SGD applied to the loss; the learner still takes ordinary AdamW steps on a mirror-descent objective.
- NPO is **not** the same object as the Nesterov momentum in the mirrored technique entry [`sgd-momentum-and-nesterov`](../pretrain-index/optimization/optimizers/sgd-momentum-and-nesterov.md), which is an optimizer update rule. The shared name is historical: the anchor recurrence is an exponential moving average with a Nesterov-style velocity correction.
- NPO is **not** a preference-optimization method and does not fit a reward model. It is a policy-gradient replacement for the RLVR stage, in the family that reads Policy Mirror Descent (PMD) as a regression objective, next to BPO, and in the family that removes importance ratios by centering scores under the behavior policy, next to Score Centering (SC) and TIS-SC.

## 2. The problem the paper targets

The setting is asynchronous RL with verifiable rewards. Rollout workers generate trajectories with a sampler such as vLLM while the learner updates; weights are synchronized periodically, so each trajectory can come from a policy several versions old (**policy staleness**), and the sampler's numerics can differ from the trainer's (**training-inference mismatch**, in the paper's experiments a simulated W4A16 FP4 quantized rollout stack evaluated against unquantized learner weights).

The paper's diagnosis has two failure modes. Unanchored methods such as GRPO, GSPO, SC, and TIS-SC depend on importance-sampling ratios whose variance grows with staleness and mismatch, so clipping fails and the policy either collapses in task accuracy or drifts in general-text perplexity. Freezing the anchor at the base model `pi_0` fixes forgetting but caps task progress, because every update keeps pulling the policy back to its starting point. The proposed resolution is an anchor that **moves**: a slow average of the learner's parameters, with a lookahead term toward the current policy.

## 3. Method

### 3.1 Formulation

The learner is `pi_theta`, its slow average is `m`, and the anchor policy is `pi_phi`. At step `k` the learner solves a mirror-descent update against the anchor,

```text
theta_{k+1} = argmax_theta E_{s~mu}[ E_{a~pi_theta}[A^mu(s,a)] - KL( pi_theta(.|s) || pi_phi_k(.|s) ) ],
```

where the advantage `A^mu` is defined under the behavior policy `mu` and is mean-zero under it. The anchor is then updated by

```text
m_{k+1}   = beta * m_k + (1 - beta) * theta_{k+1}          (slow average)
phi_{k+1} = alpha * theta_{k+1} + (1 - alpha) * m_{k+1}    (lookahead)
```

with `beta` in `[0,1)` and `alpha` in `[0,1)`. The two knobs are separated on purpose: `beta` sets how long the slow average remembers past iterates (roughly `1/(1-beta)` updates), and `alpha` sets how close the anchor stays to the current learner and therefore how strong the pullback is. Setting `alpha = 0` gives a plain moving average; `alpha = 0` with `beta -> 1` recovers the frozen anchor `pi_0`. Eliminating `m` gives an equivalent recurrence in `phi` alone,

```text
phi_{k+1} = beta * phi_k + (1 - beta) * theta_{k+1} + alpha * beta * (theta_{k+1} - theta_k),
```

which is the moving average plus a Nesterov-style velocity correction.

### 3.2 Why the loss is ratio-free

For a fixed behavior policy the mirror-descent objective decouples across states, and its optimum satisfies

```text
log( pi_{theta_{k+1}}(a|s) / pi_{phi_k}(a|s) ) - A^mu(s,a) = -log Z_k(s),
```

where `Z_k(s)` is an intractable normalizer that is the same for every action. The right-hand side is constant across actions, so a function of `a` is constant on the support of `mu` exactly when its variance under `mu` is zero. The paper therefore fits the left-hand side by minimizing its residual variance under `mu`, which needs no importance ratio `pi_theta / mu`. Expanding the variance separates a reward term from a nonnegative trust-region term and yields the training loss

```text
L_NPO(theta; phi_k) = E_{x, {y_i}~mu}[ (1/N) sum_{i,t} ( -Ahat_i * h_theta(s_{i,t}, a_{i,t})
                                                     + 0.5 * E_{v~mu(.|s_{i,t})}[ h_theta(s_{i,t}, v)^2 ] ) ],
```

where `h_theta(s,a) = log(pi_theta(a|s)/pi_phi(a|s)) - E_{v~mu(.|s)}[ log(pi_theta(v|s)/pi_phi(v|s)) ]` is the centered log-ratio, `Ahat_i` is the group-centered reward, and `N` is the total number of rollout tokens. The second term is the analytic regularizer; the first aligns the learner's log-ratio with high-advantage tokens.

The gradient of the statewise loss has a clean shape: `-E_{a~mu}[(A^mu(s,a) - h_theta(s,a)) * grad_theta h_theta(s,a)]`, which is a policy gradient with an advantage **offset by the learner-to-anchor log-ratio** and a score centered under `mu`. With `alpha = 0` the anchor term vanishes and the update reduces to anchor-free score centering; with a sequence-level KL to the latest policy it would resemble BPO, which is the closest baseline in the paper.

In logit space the regularizer equals `0.5 * Var_{v~mu}(z_theta - z_phi_k)`. Any radial logit inflation (`z_theta = gamma * z_phi_k` with `gamma > 1`, that is, temperature sharpening) therefore incurs a quadratic penalty proportional to `(gamma-1)^2 * Var(z_phi_k)`. This is the paper's explanation for why PMD-style objectives leave a smaller sharpening gap than unanchored linear policy gradients, and it is a structural claim about the objective, not a measured result.

### 3.3 Practical details

- **Top-K plus tail.** Storing full vocabulary distributions for every rollout token is infeasible, so the sampler records the top `K = 128` token ids and log-probabilities plus one collapsed tail bucket; the tail log-mass is computed in FP64 and the sampled token uses its exact vocabulary-normalized log-probability. The centering expectation and variance are evaluated over this `K+1` partition.
- **FP32 anchor.** The anchor is maintained in FP32 and materialized directly from the recurrence, because evaluating the eliminated form in BF16 cancels when `alpha` is near 1.
- **Group scaling.** With a finite group size `G`, the group-centered advantage is scaled by `(G-1)/G` so the estimator remains unbiased; the paper uses `G = 8`.

## 4. Experimental setup

All setup values below are from the paper's Section 4.1 and Appendix B.

| Item | Detail |
|---|---|
| Models | Qwen3.6-35B-A3B for the three main tasks; Qwen3.5-2B for a Countdown ablation and a separate 2B agentic check |
| Data and tasks | Countdown with five operands; Math trained on DAPO-Math-17k and evaluated on AIME 2024-2026; agentic RL on ALFWorld, Sokoban, and WebShop trained jointly |
| Updates | 3,200 policy updates on Countdown and agentic RL, 1,600 on Math and the 2B ablation |
| Evaluation | step 0 and every 160 updates, eight samples per instance at temperature 1.0; Pass@1 and Best@8 on 256 held-out Countdown problems (128 for the ablation); AIME averaged over 30 problems per year; agentic success over 64 tasks per environment |
| Asynchrony | rollouts generated with vLLM; weights synchronized every 32 optimizer steps; six-cycle warm-up; staleness limit 16 cycles |
| Quantization | W4A16 group-size-128 rounding of rollout weights, dequantized before inference; validation and perplexity use unquantized learner weights |
| Mean policy lag | 2.73 versions (Countdown), 1.64 (Math), 5.85 (agentic), 1.24 (ablation default) |
| Hardware | 16 A100-80GB for training plus 16 for rollouts (35B); 4 plus 4 (2B ablation), 8 plus 8 for the 2B agentic check |
| Optimization | BF16 mixed precision, AdamW, learning rate 2e-6 (35B) and 5e-6 (2B); one optimizer step per update on 16 prompts times 8 rollouts (128 trajectories), temperature 1, top-p 1 |
| Response limit | 4,096 tokens (35B), 2,048 (ablation) |
| NPO settings | fixed `beta = 0.99`, `alpha = 0.90` in every main run, top-128 plus tail partition, mean-centered group advantages |
| General capability | perplexity on 701 documents (360 for the ablation) over nine domains: WikiText-103, FineWeb-Edu, C4, PG-19, arXiv, PubMed, CNN/DailyMail, CodeParrot, and non-math UltraChat; `Delta PPL` is relative to each run's own step-0 value |

The paper states that all methods within an experiment share the same number of updates, batch size, synchronization schedule, and GPU allocation.

## 5. Reported results

All values are author-reported peaks (the selected best evaluation of each run) with the general-text perplexity change at that step. "GRPO-dagger" and "GSPO-dagger" are the variants that consume the sampler's log-probabilities without trainer-side recomputation.

### 5.1 Countdown (Qwen3.6-35B-A3B)

| Method | Pass@1 (%) | Best@8 (%) | Delta PPL |
|---|---:|---:|---:|
| Base model | 2.76 | 12.47 | 0.00 |
| GRPO | 65.28 | 81.63 | +0.25 |
| GRPO-dagger | 36.91 | 43.15 | +0.79 |
| GSPO | 68.16 | 87.09 | -0.02 |
| SC | 60.50 | 68.41 | +0.48 |
| TIS-SC | 52.29 | 73.02 | +0.12 |
| BPO | 35.45 | 64.39 | +0.31 |
| **NPO** | **83.98** | **91.73** | **-0.04** |

### 5.2 AIME 2024-2026 (Qwen3.6-35B-A3B)

| Method | 2024 | 2025 | 2026 | Mean | Delta PPL |
|---|---:|---:|---:|---:|---:|
| Base model | 3.49 | 0.89 | 1.04 | 1.81 | 0.00 |
| GRPO | 40.42 | 31.67 | 35.00 | 35.69 | +0.66 |
| GRPO-dagger | 11.25 | 6.25 | 1.67 | 6.39 | +0.20 |
| GSPO | 42.50 | 34.58 | 36.25 | 37.78 | -0.04 |
| GSPO-dagger | 13.75 | 9.58 | 4.17 | 9.17 | -0.02 |
| SC | 55.83 | 39.17 | 35.42 | 43.47 | +1.00 |
| TIS-SC | 56.25 | 40.83 | 47.92 | 48.33 | +0.65 |
| BPO | 20.42 | 14.17 | 17.92 | 17.50 | +0.45 |
| **NPO** | **56.67** | **46.67** | **51.67** | **51.67** | **-0.05** |

### 5.3 Agentic RL (Qwen3.6-35B-A3B)

| Method | ALFWorld | Sokoban | WebShop | Mean | Delta PPL |
|---|---:|---:|---:|---:|---:|
| Base model | 31.41 | 8.66 | 4.62 | 14.90 | 0.00 |
| GRPO | 66.80 | 27.73 | 54.10 | 49.54 | +63.21 |
| GSPO | 50.39 | 20.51 | 43.95 | 38.28 | -0.02 |
| SC | 37.11 | 6.45 | 1.95 | 15.17 | +0.43 |
| TIS-SC | 74.02 | 11.13 | 61.13 | 48.76 | +0.10 |
| BPO | 74.41 | 40.62 | 74.41 | 63.15 | +0.68 |
| **NPO** | **88.87** | **88.67** | **79.88** | **85.81** | **+0.04** |

### 5.4 End of training

The paper also reports performance at the final update, which is where the difference between "peaks early and degrades" and "improves steadily" shows up. At the end of training NPO reports 82.42 Pass@1 on Countdown, 51.67 mean Pass@1 on AIME, and 85.81 mean success on agentic RL. The baselines report 0.00 (GRPO), 32.52 (GSPO), 0.05 (SC), 0.00 (TIS-SC), and 12.94 (BPO) on Countdown; 11.67, 9.86, 0.00, 31.25, and 1.39 on AIME; and 0.00, 0.00, 0.00, 0.00, and 48.96 on agentic RL, in the same method order.

### 5.5 Forgetting versus output sharpening

Fitting one global temperature per checkpoint separates genuine capability loss (`Delta PPL*`) from the part removable by rescaling logits (the sharpening gap). The paper reports NPO's final `Delta PPL*` within `[-0.01, +0.10]` across all three 35B tasks, with a sharpening gap of 0.00-0.01 PPL; BPO keeps a sharpening gap of 0.07-0.31 PPL; GSPO has a small gap (about 0.01 PPL) but still genuine forgetting of +0.36 and +0.33 on Countdown and AIME. SC retains `Delta PPL*` of +1.20 on Countdown and +1.21 on AIME, and GRPO retains +82.20 and GSPO +7.14 on agentic RL.

### 5.6 Ablation

The Countdown ablation uses Qwen3.5-2B with 1,600 updates, so its absolute scores are not comparable to the 35B table.

| Variant | Pass@1 (%) | Best@8 (%) | Delta PPL |
|---|---:|---:|---:|
| Base model | 0.29 | 1.48 | 0.00 |
| `beta = 0.96` | 53.71 | 63.23 | +2.57 |
| `beta = 0.999` | 62.70 | 76.68 | +1.16 |
| `alpha = 0.50` | 52.83 | 77.34 | +0.94 |
| `alpha = 0.99` | 23.93 | 47.26 | +1.91 |
| **Default (`beta = 0.99`, `alpha = 0.90`)** | **64.55** | **77.51** | **+1.78** |

The paper's reading is that shortening anchor memory (`beta = 0.96`) hurts accuracy and lets perplexity reach 14.72 by the final update, extending memory (`beta = 0.999`) trades about 1.9 points of accuracy for a smaller perplexity shift, tightening the pullback (`alpha = 0.50`) lowers the perplexity shift but slows task progress, and weakening it (`alpha = 0.99`) peaks early and then collapses while perplexity diverges. Note that every 2B Countdown variant has a **positive** `Delta PPL`, so on the smaller model the anchor does not keep perplexity flat; the near-zero 35B shifts are the exception, not a demonstrated scaling law.

A separate 2B agentic check (640 updates, 8 plus 8 A100s, mean lag 4.61) reports NPO at 19.34% mean success with `Delta PPL = -0.03`, against 15.04% and +1.79 for BPO and 14.65% and -0.03 for GSPO, while GRPO, SC, and TIS-SC fall below 1% success.

## 6. Critical reading

1. **One run per configuration.** The main tables report a single training run per method and task, with no seed replication of the peak numbers. Cross-method gaps of a few points are not separated from run-to-run variance. The 2B ablation is the only place where hyperparameters are varied.
2. **Peak selection on the reported set.** Each row is the best of 21 evaluations (11 for Math) on the same evaluation set used for reporting. That protocol favors methods that improve late and penalizes methods that peak early, which is exactly the behavior the paper is arguing about. The final-update table is the cleaner comparison, and there the ordering is not marginal but catastrophic: several baselines end at or near zero accuracy.
3. **The headline gap is largely "baselines collapse".** Under this protocol (staleness limit 16 cycles, 128 trajectories per update, 3,200 updates, simulated W4A16 rollouts), GRPO, SC, TIS-SC, and GSPO degrade to near-zero on Countdown and agentic RL. Whether that reflects the objectives, the harshness of the protocol, or an interaction between the two is not separated: there is no baseline run at lower staleness, no real FP4 hardware run, and no run with trainer-side recomputation restored for every baseline.
4. **Part of the comparison measures infrastructure.** Dropping trainer-side log-probability recomputation costs GRPO 28 points on Countdown (65.28 to 36.91) and GSPO 50 points on AIME (37.78 to 9.17). NPO in turn requires the sampler to emit top-128 log-probabilities, which is its own infrastructure dependency: a rollout engine that cannot log a top-K support cannot run this objective as specified.
5. **"FP4 asynchronous training" is simulated.** The experiments round rollout weights to FP4 (W4A16, group 128) and dequantize before inference. That is a reasonable mismatch model, but it is not a result about FP4 training kernels or FP4 hardware, and the paper's abstract wording is broader than the experiment.
6. **Perplexity is the only general-capability metric.** No downstream non-reasoning benchmark, instruction-following evaluation, or safety evaluation is reported. A `Delta PPL` of -0.04 or +0.04 on a 701-document nine-domain corpus should be read as "no large drift", not as a measured preservation guarantee; the interpretable signal is the +63.21 (raw) and +82.20 (calibrated) GRPO drift on agentic RL.
7. **Lag is not matched across methods.** Mean policy lag differs (NPO 2.73 versus GRPO 2.46 on Countdown; 5.85 versus 5.75-5.82 on agentic RL). The agentic numbers are close, but on Countdown NPO sees staler rollouts than GRPO, which if anything makes its result conservative; the paper does not analyze lag as a controlled variable.
8. **The anchor knobs are not connected to the staleness schedule.** `beta = 0.99` gives an anchor memory of about 100 updates, the same order as the 32-step synchronization period and the 16-cycle staleness limit, but the paper offers no rule relating `beta`, `alpha`, and the staleness distribution, and the 35B runs do not sweep them.
9. **Cost is not reported.** NPO needs a reference/anchor worker and an FP32 anchor copy; per-update wall-clock and memory relative to the baselines are not in the paper, so the accuracy gains cannot be converted into compute-normalized gains.
10. **No independent reproduction.** The code and per-run logs are released, which makes reproduction possible in principle, but no third party has reproduced these numbers, and the archive did not run the code. The repository had no root `LICENSE` file at the inspected pin, so it is recorded as read-only and unlicensed for reuse (see [PROVENANCE.md](PROVENANCE.md)).

## 7. Boundary with existing archive material

- [RLVR and GRPO-style reasoning RL](../rlvr-grpo/README.md) covers the on-policy RLVR line: GRPO, RLOO, REINFORCE++, DAPO, Dr. GRPO, GSPO, verifiers, and the pass@k debate. This note takes the off-policy/staleness complement and does not re-argue GRPO mechanics, verifier quality, or the sharpening-versus-expansion question.
- [PivotRL](../pivotrl/README.md) covers turn-level agentic RL from expert SFT trajectories. NPO's agentic experiments use environment RL on ALFWorld, Sokoban, and WebShop, not pivot selection from SFT data; the two notes share the agentic evaluation surface but not the data pipeline.
- [Preference optimization](../preference-optimization/README.md) covers reward models, PPO-based RLHF, DPO, and direct preference methods. PMD appears there through DPO's derivation; NPO uses PMD for a verifiable-reward policy update against a moving anchor, so this note cites that lineage and does not re-derive DPO.
- In the mirrored index, [`sgd-momentum-and-nesterov`](../pretrain-index/optimization/optimizers/sgd-momentum-and-nesterov.md) is the optimizer-momentum entry that shares only the name, and [`rlp-and-quiet-star-reasoning-pretraining`](../pretrain-index/optimization/objectives-losses/rlp-and-quiet-star-reasoning-pretraining.md) covers verifier-free pretraining objectives that are a different reward source.
- Boundary checked 2026-12-27: no archive folder covers NPO, Policy Mirror Descent as a policy-optimization objective, moving-anchor regularization, or asynchronous/stale-rollout RL stability.

## 8. Evaluation guidance

A report on off-policy RL stabilization that others can build on should state:

1. the staleness distribution it actually ran (mean, median, and maximum lag), the synchronization cadence, and whether partial rollouts across versions were allowed;
2. whether trainer-side log-probability recomputation was used, and whether the sampler logged the top-K support the objective needs;
3. the rollouts' numeric path: quantization type, group size, dequantization point, and whether evaluation used quantized or unquantized weights;
4. the anchor or reference policy's exact definition, its update rule, its initialization, and its memory horizon in updates, not only a decay constant;
5. peak and final numbers separately, with the evaluation cadence and the selection protocol, since peak-of-N on the reported set is not a fixed-checkpoint result;
6. the general-capability corpus, its size and domains, and at least one downstream non-reasoning benchmark, because a nine-domain perplexity average is insensitive to small regressions;
7. compute-normalized comparisons: wall-clock and memory per update including any extra reference or anchor worker, not only task accuracy;
8. multiple seeds, or an explicit statement that single-run gaps of a few points are not resolved;
9. whether the result is author-reported or independently reproduced, and which version of each cited paper was read.

## 9. Limits and open questions

- Single v1 preprint; every number is author-reported and none was independently replicated for this note.
- One training run per configuration in the main tables; no seed study; the 2B ablation is the only hyperparameter sweep.
- The peak-selection protocol and the final-update table answer different questions; both are reported here rather than merged into one ranking.
- The comparison is not lag-matched, not recompute-matched for the dagger variants, and not hardware-matched for FP4, since FP4 is simulated.
- The moving anchor's analysis is a gradient-structure argument plus empirical curves; there is no convergence guarantee for the anchor recurrence under stale rollouts, and no stability condition tying `beta` and `alpha` to the staleness limit.
- General capability is measured by perplexity only; whether NPO preserves instruction following, calibration, or safety behavior is untested.
- The method adds a reference/anchor worker and an FP32 anchor copy; the cost is not quantified, so the accuracy gains are not yet compute-normalized.
- The released repository supports reproduction in principle (settings, run scripts, logs, and a verl fork at a stated commit), but it was not executed here, and its licensing status at the inspected pin blocks reuse of its code.

## 10. Rights and attribution

This note is original secondary synthesis under the archive's MITNC-1.0 convention and does not relicense third-party material. The paper is CC BY 4.0; preserve attribution, the arXiv identifier and version, and the license link when reusing anything from it. The code repository had no root license file at the inspected commit, so no code, logs, or configuration from it are reproduced or reused here. Nothing in this note is an independent measurement or an endorsement of the reported numbers.

Cite the paper as: Yuzhong Zhao, Lingjie Jiang, Yilin Jia, Xun Wu, Daixuan Cheng, Tengchao Lv, Zhiliang Peng, Shaohan Huang, Li Dong, Lei Cui, and Furu Wei, *Nesterov Policy Optimization*, arXiv:2612.41057v1, 24 December 2026, CC BY 4.0. Exact pins, the inspected repository snapshot, and the verification record are in [PROVENANCE.md](PROVENANCE.md).
