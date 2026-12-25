# Scaling Laws for Language Models: compute-optimal allocation, data limits, and where power laws break

*Original synthesis for the Intelligence Archive, 2026-12-24. No upstream code, weights, datasets, figures, or model artifacts are vendored; papers are linked, not redistributed. See `PROVENANCE.md` for sources, licenses, and verification limits.*

A scaling law for language models is an empirical fit of a quantity of interest -- usually cross-entropy loss, sometimes downstream accuracy -- to controllable inputs such as parameter count N, training tokens D, compute C, expert count, learning rate, or context length. The canonical result is a power law in N and D with an irreducible loss floor: L(N, D) = E + A/N^alpha + B/D^beta (Hoffmann et al., arXiv:2203.15556v1), which turns a fixed compute budget into an allocation problem. This note synthesizes that field: compute-optimal (Chinchilla) allocation and its replication, data-constrained and epoch scaling, inference-optimal and overtraining scaling, mixture-of-experts (MoE) scaling, emergent abilities and their measurement critique, hyperparameter scaling, broken neural scaling laws, and downstream/observational scaling. Every quantitative claim below is the cited authors' reported result under their own settings and was not independently reproduced for this note; cross-paper comparisons are labelled as such.

The through-line is that the clean power law is a local approximation, and each extension names a condition under which it holds or fails: the compute-optimal split of N and D assumes unlimited fresh data and ignores inference cost; data-constrained scaling adds a repeated-token term; inference-optimal scaling adds a serving term that pushes toward smaller, longer-trained models; MoE scaling adds expert count and routing; emergent-ability claims depend on the metric's continuity; hyperparameter scaling shows the fitted exponents move unless learning rate and batch size are tuned per budget; broken neural scaling laws add breakpoints and sharpness for double descent and inflections; and downstream scaling is reliable in some benchmark families and not others. This note links the ten mirrored `pretrain-index` entries for the scaling pillar rather than duplicating their pseudocode and knob lists, and adds the synthesis and boundary that the mirror does not carry.

## Boundary with existing archive material

Checked 2026-12-24 against the live repository. No top-level `scaling-laws` folder existed before this note; the pretrain-index scaling pillar mirrors 10 of 13 assigned `scaling-laws` entries under [`pretrain-index/scaling/scaling-laws/`](../pretrain-index/scaling/README.md) (see the pillar [README](../pretrain-index/scaling/README.md) and [PROVENANCE](../pretrain-index/scaling/PROVENANCE.md)). Two scaling ids, `data-constrained-epoch-scaling` (6 refs) and `overtraining-inference-optimal-scaling` (5 refs), were re-included in the mirror after local correction; this note covers their subject matter directly and links the corrected entries.

Adjacent archive topics own specific slices and are not re-argued here:

- [`diloco-family/`](../diloco-family/README.md) covers distributed scaling laws (DiLoCo scaling laws, Charles et al., arXiv:2503.09799v1); this note covers single-run dense and MoE scaling.
- [`byte-level/`](../byte-level/README.md) covers tokenizer crossovers and bits-per-byte comparability; this note treats tokenization only as a caveat on FLOP accounting and vocabulary size.
- [`optimization/`](../optimization/README.md) covers step-efficient training and optimizer benchmarks; this note treats training-step efficiency only where it changes fitted scaling exponents.
- [`state-space-models/`](../state-space-models/README.md) covers SSM scaling and hybrid comparisons; this note does not re-collect SSM results.
- [`pretraining-data-mixing/`](../pretraining-data-mixing/README.md) covers data-mixture methods; the mirror entry `data-mixing-scaling-laws` is linked from there and summarized in the method map below.
- [`rope-and-context-extension/`](../rope-and-context-extension/README.md) covers RoPE extension methods; the mirror entry `rope-and-long-context-scaling-laws` is summarized below.

## Method map

| Family | Core idea | Representative source | Mirror entry / qualification |
| --- | --- | --- | --- |
| Compute-optimal (Chinchilla) | Fit L(N, D) = E + A/N^alpha + B/D^beta; at fixed C ~ 6ND, optimal N and D grow about equally (~20 tokens per parameter) | Hoffmann et al., arXiv:2203.15556v1; Kaplan et al., arXiv:2001.08361v1 | [`chinchilla-isoflop-scaling`](../pretrain-index/scaling/scaling-laws/chinchilla-isoflop-scaling.md); replication by Besiroglu et al., arXiv:2404.10102v2 |
| Data-constrained / epoch scaling | Repeated epochs substitute for fresh tokens with decaying value; compute-optimal shifts toward larger models when data is capped | Muennighoff et al., arXiv:2305.16264v5 | [`data-constrained-epoch-scaling`](../pretrain-index/scaling/scaling-laws/data-constrained-epoch-scaling.md); repeated-data degradation in arXiv:2205.10487v1 |
| Inference-optimal / overtraining | Include inference FLOPs in the objective; optimal models are smaller and trained past Chinchilla token counts | Sardana et al., arXiv:2401.00448v3; Gadre et al., arXiv:2403.08540v2 | [`overtraining-inference-optimal-scaling`](../pretrain-index/scaling/scaling-laws/overtraining-inference-optimal-scaling.md) |
| MoE scaling | Add expert count, granularity, and routing to the fit; active vs total parameters separate | Clark et al., arXiv:2202.01169v2; Krajewski et al., arXiv:2402.07871v1 | Fine-grained experts; DeepSeekMoE, arXiv:2401.06066v1 |
| Emergent abilities | Capabilities appear sharply past a scale threshold | Wei et al., arXiv:2206.07682v2 | Critique: Schaeffer et al., arXiv:2304.15004v2 (metric discontinuity) |
| Hyperparameter scaling | Optimal learning rate and batch size follow power laws in N and D; muP transfers hyperparameters across width | Yang et al., arXiv:2203.03466v2; DeepSeek LLM, arXiv:2401.02954v1; Step Law, arXiv:2503.04715v7 | [`hyperparameter-scaling-laws-step-law`](../pretrain-index/scaling/scaling-laws/hyperparameter-scaling-laws-step-law.md); discrepancies in arXiv:2406.19146v4 |
| Broken neural scaling laws | Smoothly broken power law with breakpoints and sharpness fits double descent and inflections | Caballero et al., arXiv:2210.14891v17 | [`broken-neural-scaling-laws`](../pretrain-index/scaling/scaling-laws/broken-neural-scaling-laws.md) |
| Downstream / observational | Map loss or capability axes to benchmark accuracy without training every point | Gadre et al., arXiv:2403.08540v2; Ruan et al., arXiv:2405.10938v3; Lourie et al., arXiv:2507.00885v2 | [`observational-and-downstream-scaling-laws`](../pretrain-index/scaling/scaling-laws/observational-and-downstream-scaling-laws.md) |
| Data mixing | Predict loss from domain-mixture weights jointly with (N, D) | Ye et al., arXiv:2403.16952v2 | [`data-mixing-scaling-laws`](../pretrain-index/scaling/scaling-laws/data-mixing-scaling-laws.md) |
| Long-context / RoPE | Context length, RoPE base, and compute jointly govern long-context loss | Liu et al., arXiv:2310.05209v2; arXiv:2503.04725v2; arXiv:2510.14919v1 | [`rope-and-long-context-scaling-laws`](../pretrain-index/scaling/scaling-laws/rope-and-long-context-scaling-laws.md) |
| Synthetic rewriting / token effectiveness | Token effectiveness eta is not constant; rewrite generation FLOPs are charged | arXiv:2607.25271v1; arXiv:2610.31867v1 | [`synthetic-rewriting-and-token-effectiveness-scaling`](../pretrain-index/scaling/scaling-laws/synthetic-rewriting-and-token-effectiveness-scaling.md) |
| Test-time / speculative | Test-time compute and draft models change the pre-training allocation optimum | arXiv:2604.01411v1; arXiv:2505.07858v1; arXiv:2603.11053v1 | [`test-time-and-speculative-scaling-laws`](../pretrain-index/scaling/scaling-laws/test-time-and-speculative-scaling-laws.md) |

## Mechanism and evidence

### Compute-optimal allocation and its replication

Hoffmann et al. (arXiv:2203.15556v1) fit L(N, D) = E + A/N^alpha + B/D^beta by three methods and conclude that, at fixed C ~ 6ND, optimal N and D grow roughly equally with compute (about 20 tokens per parameter), so a 70B model trained on 1.4T tokens (Chinchilla) outperforms the 280B/300B-token Gopher at equal training FLOPs (author-reported). Kaplan et al. (arXiv:2001.08361v1) had reported much steeper parameter scaling (roughly N ~ C^0.73, D ~ C^0.27); the difference is attributed to learning-rate schedules not matched to each run's token budget and to embedding-parameter accounting. Besiroglu et al. (arXiv:2404.10102v2) re-fit Hoffmann et al.'s Approach 3 data and report that the ~20 tokens/parameter rule survives while the fitted constants and confidence intervals change. Porian et al. (arXiv:2406.19146v4) trace remaining discrepancies to warmup and cooldown choices and show that properly tuned runs shift the exponents. FLOP accounting matters at small scale: 6ND omits embedding and attention terms, which DeepSeek LLM (arXiv:2401.02954v1) counts explicitly.

### Data-constrained and epoch scaling

When fresh tokens are capped, repeated epochs substitute with decaying value. Muennighoff et al. (arXiv:2305.16264v5) report that up to about four epochs of repeated data are roughly as valuable as new data, with sharply diminishing returns beyond that, and that the compute-optimal allocation under a data cap shifts toward larger models trained for fewer epochs. Repeated data can also degrade quality and increase memorization (arXiv:2205.10487v1). The mirror's synthetic-rewriting entry extends this to generated tokens and charges the rewriter's FLOPs.

### Inference-optimal and overtraining scaling

Chinchilla minimizes training FLOPs only. Sardana et al. (arXiv:2401.00448v3) add an inference-cost term and find the optimum moves to smaller models trained on more tokens, with the shift growing with expected query volume. Gadre et al. (arXiv:2403.08540v2) report that loss and downstream error continue to scale predictably along over-training ladders far past compute-optimal token counts, enabling extrapolation from small runs. The mirror's test-time entry (arXiv:2604.01411v1) reports that test-time compute pushes the optimum further toward overtraining.

### Mixture-of-experts scaling

Clark et al. (arXiv:2202.01169v2) fit a unified scaling law for routed language models over model size, expert count, and routing, and report power-law behavior in each. Krajewski et al. (arXiv:2402.07871v1) study fine-grained experts and report that smaller, more numerous experts improve the loss-compute frontier, with optimal expert size shrinking as compute grows. DeepSeekMoE (arXiv:2401.06066v1) combines fine-grained expert segmentation with shared experts. MoE fits must distinguish active from total parameters and are sensitive to routing and load-balancing choices.

### Emergent abilities and measurement

Wei et al. (arXiv:2206.07682v2) describe abilities that are near-random at small scale and appear sharply past a threshold. Schaeffer et al. (arXiv:2304.15004v2) argue that apparent emergence can be an artifact of discontinuous or nonlinear metrics: with continuous metrics the same models show smooth improvement. The practical reading is that an emergence claim is a joint claim about the model and the metric.

### Hyperparameter scaling

Yang et al. (arXiv:2203.03466v2, Tensor Programs V / muTransfer) show that optimal hyperparameters can transfer zero-shot across width under muP parametrization. DeepSeek LLM (arXiv:2401.02954v1) fits power laws for optimal batch size and learning rate against N and D. Step Law (arXiv:2503.04715v7) reports closed-form power laws for optimal learning rate and batch size validated across thousands of models (mirror-reported). Porian et al. (arXiv:2406.19146v4) show that untuned schedules bias fitted scaling exponents, so hyperparameter scaling and compute-optimal scaling are coupled.

### Broken neural scaling laws

Caballero et al. (arXiv:2210.14891v17) replace the unbroken power law with a smoothly broken form carrying breakpoint locations and sharpness parameters, and report fits and extrapolation for double descent, sharp arithmetic inflections, and regime shifts. The mirror entry carries the functional form and pseudocode.

### Downstream and observational scaling

Gadre et al. (arXiv:2403.08540v2) map pre-training loss to downstream error along over-training ladders. Ruan et al. (arXiv:2405.10938v3) fit observational scaling laws over roughly 100 public models using low-rank capability axes and report predicting benchmark performance without training new models. Lourie et al. (arXiv:2507.00885v2) find clean linear downstream scaling in only a minority of benchmark settings (about 39%, mirror-reported), so downstream extrapolation is family-dependent. Task scaling laws via compute-efficient model ladders (arXiv:2412.04403v2) are a related approach.

## Evaluation guidance

A scaling-law report that others can build on should state: (1) the exact FLOP accounting, including embeddings, attention, and whether 6ND is used; (2) the learning-rate schedule, warmup, and cooldown matched to each token budget; (3) whether data is fresh or repeated, and the epoch count; (4) whether inference cost is in the objective and the assumed query volume; (5) the metric and its continuity, since emergence claims depend on it; (6) the fit range and the extrapolation distance; (7) held-out versus selection data for any tuned hyperparameter; (8) exact arXiv version pins, because several cited papers revised constants and exponents across versions.

## Limits and open questions

No cited result was independently replicated for this note; every number is author-reported under differing architectures, tokenizers, data, and schedules, so cross-study comparisons are labelled comparisons. Fitted exponents are sensitive to hyperparameter tuning and FLOP accounting, so constants should not be transplanted across stacks. Whether downstream scaling is predictable in general is unresolved: Ruan et al. report success with observational fits while Lourie et al. report failure in most settings. MoE scaling laws are fewer and routing-dependent. Precision-aware scaling (arXiv:2411.04330v2) is relevant but its mirror entry was excluded, so it is cited here without a mirror link. The two re-included ids (`data-constrained-epoch-scaling`, `overtraining-inference-optimal-scaling`) are covered from primary papers and the corrected mirror entries. Extrapolation far beyond the fitted range, and whether broken-law breakpoints correspond to real mechanism changes, remain open.

## References

- Kaplan et al., Scaling Laws for Neural Language Models, arXiv:2001.08361v1.
- Hoffmann et al., Training Compute-Optimal Large Language Models, arXiv:2203.15556v1.
- Besiroglu et al., Chinchilla Scaling: A replication attempt, arXiv:2404.10102v2.
- Porian et al., Resolving Discrepancies in Compute-Optimal Scaling of Language Models, arXiv:2406.19146v4.
- Muennighoff et al., Scaling Data-Constrained Language Models, arXiv:2305.16264v5.
- Hernandez et al., Scaling Laws and Interpretability of Learning from Repeated Data, arXiv:2205.10487v1.
- Sardana et al., Beyond Chinchilla-Optimal: Accounting for Inference in Language Model Scaling Laws, arXiv:2401.00448v3.
- Gadre et al., Language models scale reliably with over-training and on downstream tasks, arXiv:2403.08540v2.
- Clark et al., Unified Scaling Laws for Routed Language Models, arXiv:2202.01169v2.
- Krajewski et al., Scaling Laws for Fine-Grained Mixture of Experts, arXiv:2402.07871v1.
- DeepSeek-AI, DeepSeekMoE: Towards Ultimate Expert Specialization in Mixture-of-Experts Language Models, arXiv:2401.06066v1.
- Wei et al., Emergent Abilities of Large Language Models, arXiv:2206.07682v2.
- Schaeffer et al., Are Emergent Abilities of Large Language Models a Mirage?, arXiv:2304.15004v2.
- Yang et al., Tensor Programs V: Tuning Large Neural Networks via Zero-Shot Hyperparameter Transfer, arXiv:2203.03466v2.
- DeepSeek-AI, DeepSeek LLM: Scaling Open-Source Language Models with Longtermism, arXiv:2401.02954v1.
- Step Law authors, Predictable Scale: Part I, Step Law, arXiv:2503.04715v7.
- Caballero et al., Broken Neural Scaling Laws, arXiv:2210.14891v17.
- Ruan et al., Observational Scaling Laws and the Predictability of Language Model Performance, arXiv:2405.10938v3.
- Lourie et al., Scaling Laws Are Unreliable for Downstream Tasks: A Reality Check, arXiv:2507.00885v2.
- Task scaling ladders, arXiv:2412.04403v2.
- Ye et al., Data Mixing Laws, arXiv:2403.16952v2.
- Liu et al., Scaling Laws of RoPE-based Extrapolation, arXiv:2310.05209v2.
- L^2M: Mutual Information Scaling Law for Long-Context Language Modeling, arXiv:2503.04725v2.
- Predicting Task Performance with Context-aware Scaling Laws, arXiv:2510.14919v1.
- Bridging Compute- and Data-Optimal Pretraining, arXiv:2607.25271v1.
- Rewriting Scaling Laws for Synthetic Data with Compute and Data Constraints, arXiv:2610.31867v1.
- Test-Time Scaling Makes Overtraining Compute-Optimal, arXiv:2604.01411v1.
- Scaling Laws for Speculative Decoding, arXiv:2505.07858v1.
- Speculative Decoding Scaling Laws (SDSL), arXiv:2603.11053v1.
- Kumar et al., Scaling Laws for Precision, arXiv:2411.04330v2.
