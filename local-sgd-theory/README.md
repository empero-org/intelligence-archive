# Local SGD and federated-averaging theory: time complexity, outer optimizers, heterogeneous horizons, and overlap

*Original synthesis for the Intelligence Archive, 2026-12-22. No upstream code, data, weights, or model artifacts are vendored. See [PROVENANCE.md](PROVENANCE.md) for exact versions, licenses, and verification limits.*

This note covers the optimization theory behind low-communication distributed training. Local SGD and Federated Averaging (FedAvg) are the conceptual ancestors of DiLoCo: workers take local steps and periodically aggregate. The recent theory literature asks questions that matter directly for LLM pretraining and for judging whether checkpoint averaging/merging is actually helping: does reducing the number of communication rounds reduce *wall-clock time*, not just iteration count? How should the outer learning rate and outer momentum be set? What happens with heterogeneous worker speeds, compressed/sparse communication, and communication–computation overlap? For the systems and DiLoCo-family results, see [diloco-family](https://github.com/empero-org/intelligence-archive/tree/main/diloco-family) and [diloco-systems](https://github.com/empero-org/intelligence-archive/tree/main/diloco-systems).

## Method map

| Paper | Core question / contribution | Source | Scope / qualification |
| --- | --- | --- | --- |
| Local SGD and FedAvg through time complexity | Compares iteration complexity against *time* complexity when computation and communication each have a cost; shows canonical Local SGD can be time-suboptimal | Fradin, Richtárik, Tyurin, [arXiv:2509.23207v1](https://arxiv.org/abs/2509.23207v1) | Smooth (non)convex theory; proposes Dual Local SGD and Decaying Local SGD; includes asynchronous extensions |
| Outer optimizers in Local SGD | Analyzes the outer learning rate, momentum, and acceleration in Generalized Local SGD | Khaled et al., [arXiv:2509.10439v3](https://arxiv.org/abs/2509.10439v3) | Theory plus 150M/400M/1B Chinchilla-style language-model experiments on C4; theory is in the i.i.d. setting |
| Heterogeneous-Horizon Exact-Weight Local SGD | Adaptive node weights for local SGD with heterogeneous local horizons, batch sizes, gradient noise, and participation | Pasechnyuk-Vilensky and Takáč, [arXiv:2604.24463v2](https://arxiv.org/abs/2604.24463v2) | Convex finite-sum theory; one-step exact local-control formulation and post-local variants |
| LOSCAR-SGD | Local SGD with sparse model averaging, communication–computation overlap, and worker-specific local steps | Maziane et al., [arXiv:2605.20866v1](https://arxiv.org/abs/2605.20866v1) | Smooth non-convex convergence guarantees; data-homogeneous setting; experiments on training time and delay correction |
| LoDAdaC | Combines multiple local training, compressed communication, and AdaGrad/Adam/AMSGrad-style local updates | Liu et al., [arXiv:2604.09970v1](https://arxiv.org/abs/2604.09970v1) | Unifies adaptive local updates + compression; complexity analysis; image classification and GPT-style language-model experiments |
| SNOO (related optimizer result) | Applies Nesterov momentum to pseudo-gradients in non-distributed training | Kallusky et al., [arXiv:2510.15830v1](https://arxiv.org/abs/2510.15830v1) | 1.5–2.5× compute-factor gains up to 1e23 FLOPs; shows outer-optimizer effects can exist without distribution |
| GPA (related optimizer result) | Generalized Primal Averaging; unifies single-worker DiLoCo and Schedule-Free-style averaging | Defazio et al., [arXiv:2512.17131v3](https://arxiv.org/abs/2512.17131v3) | 8.71%/10.13%/9.58% step speedups over AdamW on Llama-160M/1B/8B; lower memory |

## 1. Iteration complexity is not wall-clock time

The Local SGD time-complexity paper makes a simple but important point: standard convergence theory counts iterations or gradient samples, while real distributed training pays both computation time `h` per gradient and communication time `tau` per synchronization. Under that model, canonical Local SGD—despite its favorable iteration-complexity bounds—is **never better in wall-clock time than both minibatch SGD and single-worker SGD (Hero SGD) in any regime, and can be strictly worse (arbitrarily larger in some regimes)**. The authors emphasize that a comparison based only on iteration count is misleading: adding local steps reduces communication rounds but changes the optimization dynamics, and the resulting time complexity can be worse than simply training on one worker or using minibatch SGD.

The paper's constructive contributions:

- **Dual Local SGD:** the canonical Local SGD aggregation has a scaling issue; the corrected update uses a `sqrt(n)` scaling (instead of `n`) on the sum of local gradients. With this modification, the analysis shows Dual Local SGD combined with Hero SGD achieves the optimal time complexity up to logarithmic factors.
- **Decaying Local SGD:** uses larger local step sizes with a schedule `eta_j = sqrt(b / ((j+1)(log K + 1))) * eta_g`, which can be much larger than the Dual Local SGD choice and is never worse up to logarithmic factors.
- **Extensions:** the same insights are extended to asynchronous and local methods.

The takeaway for practice: **do not compare distributed optimizers only by iteration count or "communication rounds to target."** Report wall-clock time, communication volume, and computation/communication overlap. A method that uses fewer rounds can still lose if its local work or communication per round is poorly matched to the hardware.

Caveats: the theory uses smoothness, unbiased gradient, and bounded-variance assumptions; constants and logarithmic factors matter; and the comparison is against idealized Hero/minibatch SGD, not against tuned DiLoCo/AdamW baselines in LLM pretraining.

## 2. The outer learning rate is a real optimization parameter

The outer-optimizers paper ([arXiv:2509.10439v3](https://arxiv.org/abs/2509.10439v3)) studies Generalized Local SGD, where each worker takes `H` local steps with inner learning rate `eta` and the server/outer step has learning rate `gamma`. It shows that the outer learning rate has a **dual role**:

1. it interpolates between two regimes: taking many effective steps at the cost of higher variance, versus taking fewer steps at reduced variance;
2. it increases robustness to inner-learning-rate tuning, compensating for an ill-tuned inner learning rate even when stochastic-gradient noise is absent.

The paper extends the analysis to outer momentum, giving additional freedom in tuning `gamma`, and analyzes an accelerated outer optimizer (Nesterov) with an unaccelerated inner optimizer, showing better dependence on the number of communication rounds `R` in the drift terms than standard Local SGD and improving on the FedAc rate. A data-dependent high-probability guarantee is also derived for Local SGD with GD as the outer optimizer. The theory suggests that **outer learning rates greater than 1 can be useful** in some regimes, contrary to the common assumption that the outer LR is simply an averaging weight. Empirically, the paper evaluates Chinchilla-style language models at 150M, 400M, and 1B parameters on C4 with different outer optimizers, including gradient descent, accelerated gradient descent, and Schedule-Free gradient descent. The theory and main results focus on the i.i.d. setting; data heterogeneity is not the main subject of this paper.

This matters for DiLoCo and local-SGD practice: the outer optimizer and its LR/momentum are not just plumbing. They can materially change the effective optimization trajectory, the variance, and the optimal batch size. It also partly explains why SNOO/GPA (below) can improve single-worker training: Nesterov momentum applied to pseudo-gradients can be valuable even without distribution.

## 3. Heterogeneous horizons and exact-weight Local SGD

The HEW-Local SGD paper ([arXiv:2604.24463v2](https://arxiv.org/abs/2604.24463v2)) studies adaptive aggregation for **heterogeneous local SGD** in convex finite-sum optimization. It allows heterogeneous local horizons (different workers take different numbers of local steps), minibatch sizes, gradient noise, and participation. It introduces HEW-Local SGD, a corrected local-SGD method that chooses node-wise server weights by minimizing an explicit one-round upper bound on the next objective value. This yields an exact local-control formulation with a threshold-simplex update, separable amplitude updates, and a one-step guarantee under arbitrary predictable participation. Two post-local variants follow: a corrected heterogeneous method and a simpler homogeneous specialization.

The paper derives global benchmark-style convergence rates, matching the qualitative communication-efficient picture of recent LocalSGD/SCAFFOLD analyses in the regimes where comparison is appropriate, while giving explicit guarantees for unequal local horizons. The authors are candid about limitations: the strongest comparisons to prior state-of-the-art hold in structured regimes; the general heterogeneous theory is less sharp; the local-control baseline is conservative (motivating the post-local variants); and the analysis is restricted to **convex** finite-sum models. It is a theory contribution, not an LLM pretraining benchmark.

## 4. Overlap, sparsity, and worker heterogeneity together

LOSCAR-SGD ([arXiv:2605.20866v1](https://arxiv.org/abs/2605.20866v1)) is a Local SGD-type method that combines four ingredients that are often studied separately:

1. local training (multiple local steps);
2. sparse model averaging (only a subset of coordinates synchronized);
3. communication–computation overlap (workers continue optimizing while communication is in flight);
4. worker-specific local-step counts (different workers take different numbers of local steps to stay roughly aligned in time).

The authors argue this is the first analyzed method combining all four features. The key new ingredient is a **delay-corrected merge rule** for sparse synchronization: when delayed synchronized information arrives, the worker should not discard the local progress made during the overlap phase; instead, it keeps the overlap progress and corrects only the synchronization disagreement. The paper proves convergence guarantees for smooth non-convex objectives; the bounds show how sparsity, overlap, and worker heterogeneity affect convergence, and the extra error from overlap-induced staleness appears as a controlled higher-order term. Experiments show that overlap reduces training time and that the delay-corrected merge outperforms naive overwriting. The study is in the data-homogeneous setting and does not claim frontier-LLM scale.

This is a useful bridge between theory and systems: it formalizes why a naive “overwrite with delayed average” can waste work, and why a corrected merge can preserve progress.

## 5. Adaptive local updates plus compressed communication

LoDAdaC ([arXiv:2604.09970v1](https://arxiv.org/abs/2604.09970v1)) asks whether two common communication-reduction strategies—**compressed communication (CC)** and **multiple local training (MLT)**—can be combined with **adaptive** decentralized optimizers such as AdaGrad, Adam, AMSGrad, and Adam-Mini. The paper proposes LoDAdaC, a unified local-training decentralized framework with adaptive gradient updates and compressed communication, compatible with both vector and matrix adaptive variants and with common compressors such as low-bit quantization and sparsification. The technical challenge is that MLT, CC, adaptive gradient updates, and decentralized communication interact: the local adaptive updates introduce nonlinearity and dynamically varying gradient scaling, complicating the consensus-error and stationarity analysis. The paper proves a combined complexity advantage and validates it on image classification and GPT-style language-model training, reporting faster convergence and better communication efficiency than existing decentralized algorithms.

Caveats: the convergence theory assumes smoothness, lower-boundedness, a doubly stochastic mixing matrix, **almost-surely bounded gradients** (which it notes is stronger than bounded variance and potentially restrictive for heavy-tailed gradients), and a contractive-error compression operator; the empirical evaluation is at a scale far below frontier LLMs; and the “privacy protection” of compression is implicit, not a formal privacy guarantee. Nevertheless, the paper is a useful example of combining communication reduction with adaptive optimizers rather than treating compression as an add-on to plain SGD.

## 6. How this connects to DiLoCo, merging, and checkpoint averaging

- **DiLoCo is a Generalized Local SGD / FedAvg variant** with large `H`, an inner adaptive optimizer (AdamW/Muon), and an outer optimizer (often Nesterov SGD). The outer-optimizer theory and SNOO/GPA results explain why the outer optimizer choice and pseudo-gradient momentum can matter even when communication is not the bottleneck.
- **Local SGD time-complexity results caution against “fewer rounds = faster” claims.** DiLoCo-family papers often report communication reduction and step/token comparison; a full accounting should include local compute, wall-clock, and peak bandwidth.
- **Sparse/overlap/heterogeneous local-SGD theory** (LOSCAR, LoDAdaC, HEW-Local SGD) is relevant to systems that combine compression with local updates, and to federated settings with uneven participation.
- **Checkpoint merging** is a complementary axis: instead of changing how local updates are computed, it changes which saved states are averaged. The single-global-merging paper ([merging-distributed-aggregation](https://github.com/empero-org/intelligence-archive/tree/main/merging-distributed-aggregation)) shows that a final global merge can recover much of the benefit of sparse communication in decentralized training, provided models remain in a mergeable basin; the cross-run notes ([merging-pretraining-runs](https://github.com/empero-org/intelligence-archive/tree/main/merging-pretraining-runs)) cover the different setting of merging checkpoints across data mixtures and training runs.

## Practical guidance

- Report **wall-clock time and total communication**, not only iterations, gradient samples, or communication rounds.
- Tune the outer learning rate and outer momentum; do not assume outer LR = 1 or that it is merely an averaging weight.
- When workers have different speeds or take different local horizons, use a method with explicit heterogeneity handling (adaptive weights, worker-specific local steps, or a stated assumption that horizons are equal).
- If you overlap communication and computation, correct for staleness instead of overwriting progress.
- If you combine sparsification/quantization with adaptive local updates, check that the convergence analysis covers the interaction; compression is not free.
- Verify theoretical gains on the actual workload and hardware; smooth/convex assumptions and small-scale experiments do not guarantee frontier LLM performance.
- For DiLoCo comparisons, report both the inner and outer optimizers and the per-worker batch size; the outer optimizer alone can be a large effect.

## Critical reading and limitations

- These are **theory papers** with assumptions (smoothness, unbiased gradients, bounded variance, convexity or PL conditions, homogeneous data, etc.) that are not guaranteed in frontier pretraining. Some also include small/medium-scale experiments.
- The Local SGD time-complexity paper's negative result is about canonical Local SGD under a specific computation/communication time model; it does not imply every local-update method is worse than single-worker training. Its constructive fixes (Dual/Decaying Local SGD) are also theoretical.
- The outer-optimizer analysis is for Generalized Local SGD; applying it directly to DiLoCo with AdamW/Muon inner optimizers and momentum is heuristic unless the assumptions hold.
- HEW-Local SGD is convex finite-sum theory; its local-control baseline is conservative, and the general heterogeneous rates are less sharp.
- LOSCAR-SGD is data-homogeneous and uses smooth non-convex analysis; LoDAdaC's experiments are small-scale; neither is a frontier LLM pretraining validation.
- SNOO and GPA results are author-reported and are covered in more detail in [diloco-family](https://github.com/empero-org/intelligence-archive/tree/main/diloco-family); they are included here only to connect optimizer practice to the theory.
- No upstream code, data, weights, checkpoints, or logs are vendored here. Licenses vary; see [PROVENANCE.md](PROVENANCE.md).

## Related notes

- [DiLoCo family overview](https://github.com/empero-org/intelligence-archive/tree/main/diloco-family)
- [DiLoCo systems and resilience](https://github.com/empero-org/intelligence-archive/tree/main/diloco-systems)
- [Merging-inspired distributed aggregation](https://github.com/empero-org/intelligence-archive/tree/main/merging-distributed-aggregation)
- [Decentralized and federated pretraining](https://github.com/empero-org/intelligence-archive/tree/main/decentralized-federated-pretraining)
- [Checkpoint merging during pretraining](https://github.com/empero-org/intelligence-archive/tree/main/pretraining-checkpoint-merging)
- [Weight-averaging mechanisms](https://github.com/empero-org/intelligence-archive/tree/main/weight-averaging-mechanisms)

## Attribution

Cite the individual papers using the arXiv versions in [PROVENANCE.md](PROVENANCE.md). This note is original synthesis and commentary; it does not relicense any paper, code, data, or model.
