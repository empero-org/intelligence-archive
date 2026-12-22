# Merging-inspired aggregation in distributed and federated training

*Original synthesis for the Intelligence Archive, 2026-12-22. No upstream code, data, weights, or model artifacts are vendored. See [PROVENANCE.md](PROVENANCE.md) for exact versions, licenses, and verification limits.*

This note is about the two-way street between **model merging** and **distributed/federated training**. In one direction, a distributed training loop repeatedly merges local model replicas: DiLoCo's pseudo-gradient is a task-vector-like displacement from the previous global state, and its outer step can be replaced by a merging rule. In the other direction, decentralized or federated training can use a final (or occasional) global merge to combine models trained on different data, and federated personalization can merge a shared global model with a client-local model. The [DiLoCo family overview](https://github.com/empero-org/intelligence-archive/tree/main/diloco-family) covers the core distributed optimizer; this note focuses on the merging methods and the evidence for using them inside distributed loops.

## 1. The central analogy: outer aggregation as a merge

With SGD as the outer optimizer, DiLoCo's update is

```text
theta^(t) = theta^(t-1) - eta_out * mean_i (theta^(t-1) - theta_i^(t))
```

Each local model `theta_i^(t)` is a short local training run starting from `theta^(t-1)`. The quantity `theta_i^(t) - theta^(t-1)` is a displacement from the shared starting state—structurally the same object as a task vector in model merging. Averaging those displacements and applying them to the global state is a task-arithmetic merge, repeated every outer round. When the outer optimizer is SGD and the inner optimizer is SGD, this is exactly a local-SGD/FedAvg-style update; when there is one outer round, it is a one-shot model soup.

The analogy motivates a concrete question: *do merging methods designed for one-shot multi-task specialization also work as iterative outer aggregators in distributed pretraining?* IsoLoCo ([arXiv:2607.03011v1](https://arxiv.org/abs/2607.03011v1)) tests this directly.

## 2. IsoLoCo: merging rules as DiLoCo outer aggregators

### Setup and comparison

IsoLoCo trains Llama-style decoder-only models on DCLM with a Chinchilla 20× token budget, sequence length 2048, AdamW inner optimizer, and SGD with Nesterov momentum as the DiLoCo outer optimizer. The main comparison at 178M parameters uses 8 workers and `H=30` inner steps. Table 1 of the paper compares simple pseudo-gradient averaging with several merging rules applied as the outer aggregator:

| Aggregation | Validation loss |
| --- | ---: |
| AdamW data parallel | 2.881 |
| DiLoCo SGD | 2.990 |
| DiLoCo SGD + TIES | 2.997 |
| DiLoCo SGD + DARE | 2.993 |
| DiLoCo SGD + TSV-M | 3.160 |
| DiLoCo SGD + Iso-C | 2.929 |
| DiLoCo SGD + Iso-CTS | 2.986 |

TIES and DARE stayed close to DiLoCo SGD only at the lowest sparsity tested (0.1) and degraded as sparsity increased; the authors interpret this as sparsity-based merging not being a useful perspective for improving DiLoCo aggregation. TSV-M was worse than plain DiLoCo SGD. **Iso-C** was the clear winner among the tested merging rules.

### What Iso-C is

Iso-C comes from *No Task Left Behind: Isotropic Model Merging with Common and Task-Specific Subspaces* (Marczak et al., [arXiv:2502.04959v3](https://arxiv.org/abs/2502.04959v3)). The paper studies task matrices—weight updates applied to a pretrained model—and shows that alignment between the singular components of task-specific and merged matrices correlates with performance improvement over the base. It proposes an isotropic merging framework that flattens the singular value spectrum of task matrices, improving alignment, and incorporates both common and task-specific subspaces. The method is training-free and reports state-of-the-art results on vision and language tasks in its own paper.

In IsoLoCo, Iso-C is applied to the pseudo-gradient matrices as the outer aggregation rule. The paper's directional analysis suggests the gains come mainly from **clipping high singular values down to the mean** rather than boosting low singular values: on its 178M diagnostic, the baseline DiLoCo loss was 2.950; full IsoLoCo reached 2.889, a `clip_high` variant reached 2.894, and a `clip_low` variant reached 2.931.

### IsoLoCo results

IsoLoCo adapts Iso-C for distributed training by equipping it with Nesterov momentum. Reported results:

- **178M, H=30:** the improvement over DiLoCo grows from **0.027 loss** at `R=1` (about 0.9%) to **0.195** at `R=128` (about 5.8%).
- **512M:** the improvement grows from **0.041** (1.6%) at `R=1` to **0.147** (5.1%) at `R=64`.
- **1B, R=8:** IsoLoCo reports **2.421** vs **2.450** for DiLoCo (1.2%).
- **Fast implementation:** replacing SVD with a Newton–Schulz iteration and an RMS proxy for the singular-value mean gives up to two orders of magnitude faster orthogonalization, about **15% end-to-end speedup**, with roughly **0.45%** loss degradation in the reported comparison.
- **Composition with Muon:** IsoLoCo with a Muon inner optimizer achieves the lowest validation loss among compared methods for `R ≥ 32`; with an AdamW inner optimizer it matches or surpasses MuLoCo at high worker counts at a fraction of the orthogonalization cost.

Stated limits: no evaluation beyond 1B parameters, beyond dense Transformers (no MoE/efficient-attention/hybrid architectures), or beyond language modeling; no convergence proof for merging-based outer steps; and the orthogonalization has real compute cost. This is the strongest existing proof of concept that a model-merging method can improve distributed pretraining, but it is not a frontier-scale validation.

## 3. Single global merging in decentralized learning

A different and surprisingly strong result comes from *On the Surprising Effectiveness of a Single Global Merging in Decentralized Learning* (Zhu et al., [arXiv:2507.06542v4](https://arxiv.org/abs/2507.06542v4)). In decentralized SGD, agents communicate only with random peers; the paper studies **when** and **how often** to allocate communication budget, including a final fully connected step implemented as parameter averaging over all agents (a single global merge).

The empirical setup includes 32-agent non-IID Tiny ImageNet training with CLIP ViT-B/32 and ResNet-18 (Dirichlet `alpha=0.1`), and 16-agent CIFAR-100 ResNet-18 with decentralized SGD/AdamW. Reported findings:

- Concentrating fully connected communication in the **later stages** of training improves final test performance compared with spreading the same budget uniformly.
- A **single global merging at the end** can significantly improve global test performance, even under severely constrained communication and high data heterogeneity, approaching the performance of federated learning in the reported figures.
- **Limited but non-zero peer communication preserves “mergeability”** of local models trained on different data: the models do not reach consensus, but they form a shared high-loss ring around a low-loss basin, so their average falls into the low-loss basin. Under complete local training (no communication), this mergeability does not hold in the reported experiments.
- The theoretical analysis shows that the globally merged model of decentralized SGD can match the convergence rate of parallel SGD (Theorem 1/Proposition 2) and gives an explanation for why late communication helps (Proposition 3).

The authors explicitly note limits: the empirical findings are primarily in the **vision domain**; some experiments use decentralized AdamW while the theory is on decentralized SGD (they report observations consistent with decentralized SGD); and this is a different setting from LLM pretraining. The main conceptual contribution is the demonstration that **final averaging can recover much of the benefit of communication even when intermediate communication is sparse**, provided there has been enough communication to keep the local models in a mergeable basin.

## 4. Federated merging and personalization

Two recent federated-learning papers apply merging concepts to the client/server setting.

### FedFiOT: Fisher-weighted optimal transport for one-shot/few-round FL

FedFiOT (Nguyen et al., [arXiv:2611.06783v1](https://arxiv.org/abs/2611.06783v1)) targets one-shot and few-round federated learning, where clients train for only one or a few rounds before aggregating. The problem is that client models drift apart: neurons that learn similar features can occupy different positions, and parameters can have different importance across heterogeneous clients, so direct averaging may combine mismatched neurons and weight parameters equally despite differing importance.

FedFiOT uses **Fisher information** to quantify parameter importance and guide both neuron alignment and model aggregation. It jointly optimizes neuron correspondences and global model parameters through alternating minimization of a shared Fisher-weighted objective. The paper proves that the procedure monotonically decreases the layer-wise merging objective and establishes a stationarity bound quantifying the effects of client heterogeneity and nonuniform Fisher weighting. Experiments on image-recognition federated learning with CIFAR-10, SVHN, and CINIC-10 (using a small CNN and Dirichlet client partitions) report consistent improvements over nine baselines in one-shot and few-round FL. A diagonal Fisher estimate doubles the uploaded scalars relative to FedAvg unless quantized; the paper reports matching FedAvg's communication cost using quantization. License: **CC BY-NC-SA 4.0**. This is a vision/federated-learning result, not LLM pretraining.

### Potara: federated-local model merging for personalization

Potara (Zou et al., [arXiv:2602.18658v2](https://arxiv.org/abs/2602.18658v2)) studies task-level heterogeneity in federated deployments with parameter-efficient fine-tuning (LoRA). Each client needs a personalized model that balances general knowledge with local knowledge. Potara constructs a personalized model by merging two complementary models: a **federated model** capturing general knowledge and a **local model** capturing personalized knowledge.

Using linear mode connectivity, the paper shows that the expected task loss admits a variance-trace upper bound; minimizing that bound yields **closed-form optimal mixing weights** that are guaranteed to give a tighter bound for the merged model than for either the federated or local model alone. Experiments on vision and language benchmarks report improved personalization while reducing communication. This is a post-training/personalization setting, not pretraining checkpoint merging, but it is a clear example of principled, theory-driven mixing weights rather than heuristic interpolation.

## 5. What generalizes—and what does not

The combined evidence suggests several distinctions:

- **One-shot task specialization vs iterative same-objective aggregation.** TIES and DARE were designed to resolve conflicts among experts fine-tuned on different tasks; in IsoLoCo's iterative DiLoCo tests, they did not improve over plain pseudo-gradient averaging, while isotropic merging (Iso-C) did. A merging rule's value depends on the structure of the updates, not only on the name.
- **Frequent aggregation vs one final merge.** IsoLoCo replaces the recurring outer step; single-global-merging studies show that even one final average can be very valuable when local models remain mergeable. These are complementary levers: improve the recurring aggregate and/or preserve mergeability for a final merge.
- **Alignment before averaging.** When client models drift substantially (few-round FL, independent training, heterogeneous data), aligning neurons or subspaces before averaging can matter more than the averaging coefficients; FedFiOT and the independent-model alignment work in [merging-pretraining-runs](https://github.com/empero-org/intelligence-archive/tree/main/merging-pretraining-runs) make this point in different settings.
- **Theory-driven weights.** Potara's closed-form mixing weights and IsoLoCo's singular-value clip are examples of using a structural objective (variance bound, singular-value alignment) instead of grid-searched coefficients. Whether they beat simple tuned averages depends on the setup.

## Practical guidance

- State what is being merged and why: local pseudo-gradients in an iterative optimizer, full client models in a one-shot/few-round merge, or a global-plus-local pair for personalization.
- Compare against **simple averaging** under the same communication budget and the same number of local steps; report the DiLoCo/FL baseline, not only other merging methods.
- Report worker/client count, local steps, data heterogeneity, communication topology/volume, and the number of rounds; these change the result as much as the merging rule.
- If averaging coefficients are learned or optimized, report the optimization objective and the held-out evaluation; check whether gains survive a separate test set.
- In few-round FL with heterogeneous clients, consider alignment/importance weighting before averaging; in iterative distributed pretraining, consider whether the merging rule is appropriate for same-objective pseudo-gradients.
- Do not assume vision/FL results transfer to LLM pretraining or vice versa; the scales, data heterogeneity, and update structures differ.
- Evaluate the final model on the target tasks after any post-training; a better merge on the training objective is not a guarantee of better downstream behavior.

## Critical reading and limitations

- All results are **author-reported** and not independently replicated. IsoLoCo is evaluated only up to 1B dense Transformer language models, with no MoE/efficient-attention/hybrid tests and no convergence proof. Single-global-merging experiments are vision tasks (Tiny ImageNet, CIFAR-100), and several use decentralized AdamW while the theory is on decentralized SGD. FedFiOT and Potara are federated-learning settings, not LLM pretraining.
- Iso-C's original paper reports state-of-the-art vision/language merging results, but its behavior as an outer aggregator depends on the pseudo-gradient structure; the IsoLoCo paper's directional analysis is a diagnostic, not a general theorem.
- FedFiOT's Fisher-weighted optimal-transport alignment adds compute and hyperparameters; its CC BY-NC-SA 4.0 license is a reuse caveat. Potara's closed-form weights rely on a linear-mode-connectivity/variance-trace bound whose applicability to other architectures should be checked.
- Communication savings and quality trade-offs are setup-dependent; compare baselines and metrics carefully.
- No upstream code, data, weights, checkpoints, or logs are vendored here. Code links are for provenance only and were not executed or license-audited.

## Related notes

- [DiLoCo family overview](https://github.com/empero-org/intelligence-archive/tree/main/diloco-family)
- [DiLoCo systems and resilience](https://github.com/empero-org/intelligence-archive/tree/main/diloco-systems)
- [Decentralized and federated pretraining](https://github.com/empero-org/intelligence-archive/tree/main/decentralized-federated-pretraining)
- [Local SGD and federated-averaging theory](https://github.com/empero-org/intelligence-archive/tree/main/local-sgd-theory)
- [Checkpoint merging during pretraining](https://github.com/empero-org/intelligence-archive/tree/main/pretraining-checkpoint-merging)
- [Merging across pretraining runs](https://github.com/empero-org/intelligence-archive/tree/main/merging-pretraining-runs)

## Attribution

Cite the individual papers using the arXiv versions in [PROVENANCE.md](PROVENANCE.md). This note is original synthesis and commentary; it does not relicense any paper, code, data, or model.
