# Merging across pretraining runs: data mixtures, trajectories, continual-pretraining experts, and independent checkpoints

*Original synthesis for the Intelligence Archive, 2026-12-22. No upstream code, data, weights, or model artifacts are vendored. See [PROVENANCE.md](PROVENANCE.md) for exact versions, licenses, and verification limits.*

The [previous note](https://github.com/empero-org/intelligence-archive/tree/main/pretraining-checkpoint-merging) covered merging checkpoints from a single trajectory. This note covers the harder case: merging checkpoints that come from **different runs or branches**—nearby data mixtures, independently forked mid-training trajectories, continued-pretraining experts, or fully independent pretraining runs. The shared base or shared early checkpoint still matters: the more the runs have diverged, the less arithmetic behaves like a simple average and the more the merge depends on alignment, compatibility screening, or weighting.

## Method map

| Setting | Method | Source | What is merged |
| --- | --- | --- | --- |
| Late-stage annealing with different data orders | Checkpoint soup | Team OLMo, [arXiv:2501.00656v3](https://arxiv.org/abs/2501.00656v3) | Models from repeated annealing runs with different random data orders |
| Mid-training with nearby data-mixture variants | Equal-weight model soup | Liu et al., [arXiv:2609.00791v1](https://arxiv.org/abs/2609.00791v1) | Three mid-training runs that share a base mixture and differ in STEM/reasoning subsets |
| Late-stage runs with nearby data mixtures | Mix Merge | Liu et al., [arXiv:2612.34421v1](https://arxiv.org/abs/2612.34421v1) | Validation-selected periodic checkpoints across runs; balanced or global top-k selection |
| Data-mixture search via merged component models | DeMix | Li et al., [arXiv:2602.00747v1](https://arxiv.org/abs/2602.00747v1) | Component models trained on individual candidate datasets; weighted merging emulates mixture ratios; 22T-token DeMix Corpora released |
| Mid-training branches from a shared checkpoint | Trajectory Soup | Huang et al., [arXiv:2609.37169v1](https://arxiv.org/abs/2609.37169v1) | Top-k checkpoints within each branch, then branch anchors |
| Continual pretraining experts from a shared base | Task Arithmetic, TIES, DARE-TIES | Ueda et al., [arXiv:2511.02451v1](https://arxiv.org/abs/2511.02451v1) | Base plus Finance, Math, and Japanese CPT experts |
| Independently trained Transformers | Dual learned matching (LMC-DM) | Li and Shen, [arXiv:2606.23607v1](https://arxiv.org/abs/2606.23607v1) | Two independently trained checkpoints after symmetry alignment |
| Independently trained models across distributions | Permutation-based reciprocal-orthogonality merging | Ito et al., [arXiv:2611.13016v1](https://arxiv.org/abs/2611.13016v1) | Permutation-aligned models merged across training distributions |
| Fine-tune experts (boundary/caution) | Simple averaging, TA, TIES, DARE-TIES, Greedy Soup | Kozodoi et al., [arXiv:2607.11997v2](https://arxiv.org/abs/2607.11997v2); Tian, [arXiv:2612.30467v1](https://arxiv.org/abs/2612.30467v1) | Domain fine-tunes; included here as a warning about training duration and exclusive-knowledge retention, not as pretraining evidence |

## Documented cross-run practice

### OLMo 2 checkpoint soups

The OLMo 2 report describes repeated annealing with different random data orders and averaging the resulting models “to get the most out of this high-quality data, and to find a better local minimum.” For OLMo 2 7B, three annealing runs of 50B tokens each were averaged. For 13B and 32B, three 100B-token runs were followed by a fourth 300B-token run, and all four models were averaged. Beyond the recipe statement, Table 14 reports a controlled comparison on six mid-training mixes from a 7B pretrained checkpoint: in every mix, a 3-checkpoint soup trained on different data permutations was equal to or better than the best single checkpoint on the reported OLMES/MMLU/GSM* metrics (for example, mix A moves OLMES MCF from 75.6 to 77.0 and GSM* from 71.0 to 74.0). This is a controlled 7B result, not a frontier-scale ablation.

### Instella-MoE mid-training soup

Instella-MoE is a 16B-total/2.8B-active MoE trained on 7.1T pretraining tokens. Its ~100B-token mid-training stage trains three variants that share the same Dolma 3 Dolmino 100B base mixture and differ only in a few STEM/reasoning subsets: v1 uses the original 100B mix, v2 replaces a STEM-heavy crawl subset with its full version, and v3 additionally expands several math/code/reasoning subsets to about 104B tokens. Each variant uses the same peak LR (2e-4), global batch size (1024), and linear decay. The three resulting checkpoints are combined by **equal-weight souping**.

The report's Table 5 gives the average score across its 12 benchmarks as **77.78** for the pretraining checkpoint, **79.23 / 79.11 / 79.73** for v1/v2/v3, and **80.90** for the soup. That is a reported average gain of about 1.2 points over the best single mid-training variant. This is a clear, documented example of a mixture-diversified soup, although it is a single model-family result and not an independent replication.

## Mix Merge: averaging across nearby data mixtures at 124B scale

Mix Merge is the most direct large-scale study of cross-mixture checkpoint averaging. It starts from the observation that large pretraining runs often train several late-stage runs from a shared checkpoint with slightly different data mixtures and keep only the best run. Given `R` runs trained from the same checkpoint on nearby mixtures, Mix Merge selects periodic checkpoints by validation score and averages them. Two selection rules are compared:

- **Balanced selection:** for `k` checkpoints, take the top `k/R` checkpoints from each run, so each mixture receives equal weight.
- **Global top-k:** take the overall top `k` checkpoints across all runs, regardless of how many come from each run.

The experiments use Ling-3.0-flash (124B total, 5.1B active) and Ling-3.0-tiny (7.9B total, 1.3B active), all in a WSM-style decay-free final stage starting from the same pretrained checkpoint. The 124B runs train for up to 600B tokens each (1.8T tokens across three runs); the 7.9B runs train for 650B tokens each (1.95T across three runs). The sweep covers 613 models, 466 merges, and 21,455 benchmark evaluations across 35 benchmarks.

Reported 124B results:

- Best single checkpoint: **66.08** average.
- Best 600B single-run merge: **66.62**.
- Mix Merge under the **same 600B total token budget**: **67.23** (**+0.61** over the best single-run merge).
- Mix Merge using **complete 600B runs**: **67.75** (**+1.14** over the best single-run merge, **+1.67** over the best single checkpoint).
- All 16 pairwise and three-run setups at 600B beat the best single-run merge.
- Balanced selection tends to win at tighter total budgets (300B–500B), by +0.06 to +0.17 over global top-k; global top-k can win when one run is clearly stronger.
- Under a fixed total budget, two runs beat three because splitting the budget three ways leaves each run too short; once each run gets the full 600B, three runs take the lead.

The gain is much smaller at 7.9B: **+0.11 to +0.20** in the reported comparisons. The authors call out this sharp gap between 7.9B and 124B as an open scaling question and report that the vision-language and financial 124B variants also improved.

The theoretical intuition is a local quadratic decomposition. Write a checkpoint from run `r` at step `t` as

```text
theta_{r,t} = theta_bar + u_r + v_{r,t}
```

where `u_r` is the persistent deviation of run `r`’s data mixture from the average mixture and `v_{r,t}` is within-run stochastic/optimization noise. Single-run checkpoint averaging can only reduce the `v` term; averaging across mixtures also reduces the `u` term. Under a local quadratic model, the expected excess loss has a mixture-deviation part proportional to `(rho_D + (1-rho_D) * sum_r w_r^2)` and a within-run part proportional to `(rho_xi * sum_r w_r^2 + (1-rho_xi)/k)`, where `rho_D` and `rho_xi` measure cross-run and cross-step correlation. Balanced weights `w_r=1/R` minimize `sum_r w_r^2`, so equal per-run weighting is the variance-optimal choice in the symmetric case. The `1/R` dependence also predicts diminishing returns as more runs are added and a fixed-budget penalty when each run becomes too short.

Limits stated by the authors: the exact boundaries where Mix Merge helps are unknown; the 7.9B-to-124B gap leaves intermediate scales and architectures open; all runs use closely related mixtures, so how far mixtures can diverge before linear averaging breaks down is unknown; and ranking checkpoints and evaluating candidate merges adds evaluation cost (small relative to training, but not zero). In their experience, complex merging algorithms did not consistently beat simple uniform averaging across setups and budgets.

## DeMix: merging component models as a data-mixture proxy

DeMix ([arXiv:2602.00747v1](https://arxiv.org/abs/2602.00747v1)) uses merging in a different direction from Mix Merge: instead of merging checkpoints from several mixtures, it trains a **component model on each candidate dataset** and then constructs proxy models by **weighted model merging** over those component models, with the merging weights representing a target data-mixture ratio. This lets the search procedure evaluate effectively unlimited sampled mixtures without training a separate proxy model for every ratio.

The paper reports that these model-merged proxies preserve the performance ordering of reference models trained directly on sampled data mixtures better than traditional small-scale training proxies. At a 211B-token proxy budget, its Table 2 reports macro-average Spearman rank correlation **0.81** and top-25% correlation **0.59**, versus 0.53/0.20 for training-based proxies at a comparable budget; reaching a similar level with trained proxies required **1,344B tokens**, a **6.4×** increase. The search then predicts an optimal mixture and validates it by training a 1.7B model on 50B tokens, where DeMix reports better benchmark results than RegMix and CLIMB at lower search cost. It also releases the 22T-token DeMix Corpora with validated mixtures. Code is linked by the paper (`Lucius-lsr/DeMix`), but was not audited or executed here.

This is an application of merging as a **search surrogate**, not a claim that a merged model is a faithful substitute for training on every mixture. It depends on the component models sharing a compatible base/lineage and on the proxy ranking transferring to the target scale; the paper validates its final mixture on a 1.7B model rather than a frontier model.

## Trajectory Soup: combining intra-trajectory and inter-trajectory averaging

Trajectory Soup studies mid-training saturation: a single serial trajectory’s downstream performance improves, plateaus, and can eventually degrade. Rather than spending the whole budget on one longer run, it forks several independent branches from a shared checkpoint and spends the budget across shorter runs. Each branch is a controlled recipe variation—different data-shuffling seed, peak LR, global batch size, LR schedule, or optimizer—and a branch is admitted only if its relative training-loss gap to the baseline is at most 0.01 at the same token horizon. Branches are thus *compatible but directionally diverse*.

The method has two averaging levels:

1. **Intra-trajectory:** rank checkpoints within each branch by validation loss and average the top `K` checkpoints into a branch anchor.
2. **Inter-trajectory:** average the branch anchors across the `N` admitted branches.

Because both stages are uniform averages, the result is algebraically the same as averaging the selected `NK` checkpoints, but the hierarchical view separates two error sources. A local quadratic bias–variance analysis gives

```text
E[L(theta_TrajSoup)] - L* = B_soup(K) + V_intra / (N * K_eff(K)) + V_inter / N
```

where `B_soup(K)` is the selection/mean displacement bias, `V_intra` is within-trajectory fluctuation, `V_inter` is persistent branch variation, and `K_eff(K)` is an effective checkpoint count that accounts for correlation. The theoretical account predicts that: (i) inter-trajectory averaging removes branch-level error that single-trajectory averaging cannot; (ii) uniform weights are variance-optimal under stated covariance conditions; and (iii) checkpoint selection carries a bias that bounds how many checkpoints are worth merging, so the preferred `K` can decrease as more trajectories are added.

The default experiments use Ling-3.0-Tiny (7.9B total, 1.3B active), a branch horizon of 600B tokens, and checkpoints every 25B tokens. Reported overall averages from Table 2:

| Strategy | Overall average |
| --- | ---: |
| Single-trajectory merge | 68.55 |
| Model Soup (Limited) | 68.43 |
| Model Soup (Extended) | 68.67 |
| Trajectory Soup (Limited) | 68.72 |
| Trajectory Soup (Extended) | 68.96 |

Here “Limited” is a compute-matched setting where branches share the total budget, and “Extended” keeps the per-branch budget fixed while adding branches. The advantage survives a shared SFT post-training pipeline: Trajectory Soup reaches **61.52** in the extended setting, versus **60.67 / 61.11 / 60.67** for the single-trajectory merges of the three branches. A smaller 2B-MoE WSD reproduction reports the same direction (49.64 vs the best single-trajectory merge in the limited setting; 50.07 in the extended setting). In ablations, equal weights beat 1-sqrt, rank, and reciprocal-sqrt coefficient schedules; top-K per branch beat global top-NK, tail-K, and averaging all checkpoints.

The authors list several limits: token accounting excludes checkpoint storage, validation passes, hyperparameter search, and accelerator utilization; the theory is a local quadratic model; averaging cannot remove error shared by strongly correlated branches; perturbations chosen too aggressively can push branches into regions where the merged model is worse than its members; and branch count and per-branch checkpoint count are currently chosen by validation search. Changes to the data mixture are left as a possible extension, not tested in the main experiments.

## Merging continual-pretraining experts

Ueda et al. study a different cross-run setting: a Llama-3-8B base model and three publicly released continual-pretraining (CPT) models trained by independent groups from the same base—`instruction-pretrain/finance-Llama3-8B`, `MathGenie/MathCoder2-Llama-3-8B`, and `tokyotech-llm/Llama-3-Swallow-8B-v0.1`. They compare Task Arithmetic (TA), TIES, and DARE-TIES in a three-stage framework that adds one CPT expert at a time to the base, then two, then all three, with a financial benchmark curated from 18 tasks across 8 public datasets.

The reported qualitative findings:

- Merging a CPT expert with its base recovers general knowledge that the CPT run lost, while retaining domain specialization.
- Merging two CPT experts together can improve performance over individual experts and can produce emergent cross-domain skills on some complex reasoning tasks; adding the Japanese model even improved some English tasks, suggesting cross-lingual spillover.
- Adding a third CPT expert does not scale smoothly: in Stage 3, **all tri-domain merges showed a decline in Overall performance** and OracleRetention fell below 1.0 in most cases. The authors describe this as significant interference or redundancy when combining three specialized CPTs.
- Task Arithmetic achieved the strongest gains but was hyperparameter-sensitive; TIES was more robust; DARE-TIES rarely improved performance and often degraded under low density values.
- Higher parameter similarity (lower L2 distance or higher cosine similarity) generally correlates with larger macro-gain, but similarity alone did not predict whether the merged model would exceed the best constituent.

This is not a same-trajectory checkpoints result: the experts diverged more than typical SFT specialists because CPT changes broader domain-level knowledge. The authors explicitly note that destructive interference is a larger risk in this setting. Limitations include one architecture (Llama-3-8B), three public experts, a fixed 0.1–0.9 hyperparameter grid, three methods, and evaluation confined to finance-specific tasks with general-purpose language ability left unevaluated; results are averaged over three seeds with small variance.

## Independently trained models: alignment before merging

The shared-base cases above are relatively friendly. Independently trained models—different initializations, data orders, or datasets—are much harder because their hidden units, attention heads, and residual coordinates need not align. Two recent papers attack this with Transformer symmetries.

**Dual learned matching (LMC-DM)** (Li and Shen) parameterizes functionality-preserving transformations of two pretrained Transformers—global residual-space orthogonal transforms, attention-head permutations, QK and OV circuit invertible transforms, FFN permutations, and GLU rescaling—initializes from weight matching, and then optimizes both endpoints jointly toward a shared linear interpolation path. On Pythia base-vs-deduped pairs, the loss barrier on WikiText falls from **4.60 / 4.99 / 6.28 / 9.89** for raw interpolation to **0.23 / 0.37 / 0.18 / 0.86** for LMC-DM at 1B / 410M / 160M / 14M (lower is better). It reports a barrier of **0.18** at Pythia-6.9B and **1.53** at OLMo-7B, showing that scale alone does not determine connectivity: Pythia and OLMo behave differently. ViT-L maintains above 69% ImageNet top-1 along the interpolation path. The paper is careful that this is loss-barrier/connectivity evidence, not a universal claim that independently trained models can always be merged without performance loss; the limitations note compatible architectures, dimensions, and tokenization spaces, and that some architectures have restricted symmetry groups (for example, RoPE constraints).

**Permutation-based reciprocal orthogonality** (Ito et al.) also targets independent models. It searches for layerwise permutations that promote reciprocal orthogonality, which suppresses interference between each model’s weights and the other’s representations, so both computations can coexist in the interpolated network. The permutation search is formulated as independent layerwise quadratic assignment problems and solved approximately with Frank–Wolfe. The method facilitates linear mode connectivity with less width expansion than permutation-free interpolation and can merge models trained on different data distributions; the merged predictions approximate a logit ensemble of the originals under temperature calibration.

These two papers show that merging independent checkpoints is possible but is an **alignment** problem first and an averaging problem second. They do not remove the need to evaluate the merged model; low interpolation loss is not the same as good downstream performance.

## Boundary cautions from fine-tune merging

Two recent results are about fine-tuned experts rather than pretraining checkpoints, but they are useful warnings when extending cross-run merging.

- **Training duration matters and is method-dependent** (Kozodoi et al.). Across Qwen 3.5 0.8B/2B/4B experts in five domains, simple averaging peaked with undertrained experts and degraded sharply with overfitting, while sparsification-based methods (TIES, DARE+TIES) peaked with overfitted experts because overfitted experts provide more diverse updates. Task Arithmetic and Greedy Soup sat in between. This is a fine-tuning setup, not pretraining, but it is a warning that “train longer, then merge” is not uniformly good.
- **Averaging can silently drop exclusive knowledge** (Tian, 2026). A merged Llama-3-8B checkpoint can beat both parents on aggregate candidate-strip accuracy while losing **33–49% of parent-exclusive items**. In the controlled MergeWorld environment with exact fact provenance, equal-weight averaging retained only **29–47%** of branch-exclusive facts. The paper reports an allocation law: splitting a fixed per-fact exposure budget equally across branches raised MergeWorld retention from **23–29% to 69–98%**, and raised OLMo-2-1B retention by **+28 to +32 percentage points**, with pre-merge exposure allocation as the lever. This is a fine-tune/branch-knowledge result, not a pretraining-checkpoint measurement, and it should not be assumed to transfer directly; it does caution that a merged model can score well on aggregate tests while losing branch-specific content.

## Practical guidance

For a cross-run merge report:

1. State the shared lineage precisely: same base checkpoint and tokenizer, same architecture, and how far the runs differ in data mixture, data order, LR schedule, optimizer, batch size, or horizon.
2. Report the total token budget and how it is split across runs; distinguish **fixed-total-budget** comparisons from **complete-run** merges, since they answer different questions.
3. Use a held-out validation set for checkpoint selection and coefficient selection; report the selection set size and whether reported scores are from that set or an independent test set.
4. Compare against: the best single checkpoint, the best single-run checkpoint average, an endpoint-only soup, and (where applicable) a joint-training baseline.
5. Report mean and run-to-run variance; for small differences, state whether the difference survives seed variation.
6. For independent models, report the alignment method, symmetry set, and whether the evaluation is an interpolation barrier or an actual deployed merged model.

Findings that are well supported across the cited studies:

- Cross-run averaging can beat single-run averaging even under the same total token budget, but the gain depends on scale and mixture distance (Mix Merge: +0.61 at 124B, +0.11 to +0.20 at 7.9B).
- Balanced per-run weighting is a good default when runs are comparable; global top-k can help when one run is clearly stronger.
- Two runs often beat three under a fixed total budget; three complete runs can beat two when the per-run budget is held fixed.
- Combining intra-trajectory and inter-trajectory averaging beats either alone in Trajectory Soup's reported setups, but the gain is modest (68.72–68.96 vs 68.55).
- For independent models, symmetry alignment can dramatically reduce interpolation barriers, but this is not the same as proving a high-quality merged model at every scale.

## Critical reading and limitations

- Most results are **author-reported** and not independently replicated. Mix Merge and Trajectory Soup use specific MoE families and internal training setups; Instella-MoE is a single model family; CPT merging uses one base model and three experts.
- The scale evidence is uneven: Mix Merge shows a large 124B gain but small 7.9B gain; Trajectory Soup's default model is 7.9B with a 2B reproduction; LMC-DM goes up to 6.9B/7B but reports a much higher barrier for OLMo-7B; CPT merging is 8B. Frontier-scale behavior is not established.
- Theory is mostly local quadratic or convex. It predicts when averaging should reduce variance and why balanced weights help, but not a universal downstream gain or a safe mixture-distance threshold.
- Selection uses validation data in Mix Merge, Trajectory Soup, and the Bayesian-optimized checkpoint studies. That makes reported gains optimistic unless the test set is separate; some papers explicitly note this.
- Evaluation cost is non-trivial for large sweeps (21,455 evaluations in Mix Merge) and is not included in token-based compute comparisons.
- The fine-tune cautions (training duration, exclusive-fact loss) are **different regimes** from pretraining checkpoints and are included only as boundary evidence.
- No upstream code, datasets, weights, checkpoints, figures, or logs are vendored here.

## Related notes

- [Checkpoint merging during pretraining](https://github.com/empero-org/intelligence-archive/tree/main/pretraining-checkpoint-merging): same-trajectory averaging, decay-free schedules, and kernels.
- [Weight-averaging mechanisms](https://github.com/empero-org/intelligence-archive/tree/main/weight-averaging-mechanisms): bias–variance, rank-1 geometry, lag–noise, and failure modes.
- [Model merging](../model-merging/README.md): post-training task arithmetic and interference.
- [DiLoCo family](https://github.com/empero-org/intelligence-archive/tree/main/diloco-family): iterative cross-worker aggregation during distributed pretraining.
- [Decentralized and federated training](https://github.com/empero-org/intelligence-archive/tree/main/decentralized-federated-pretraining): global merging, data sovereignty, and churn.

## Attribution

Cite the individual papers listed in the method map using the arXiv versions in [PROVENANCE.md](PROVENANCE.md). This note is original synthesis and commentary; it does not relicense any paper, code, dataset, or model.
