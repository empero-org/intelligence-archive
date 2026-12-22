# Decentralized and federated pretraining: internet-scale runs, churn, sparse communication, and data sovereignty

*Original synthesis for the Intelligence Archive, 2026-12-22. No upstream code, data, weights, or model artifacts are vendored. See [PROVENANCE.md](PROVENANCE.md) for exact versions, licenses, and verification limits.*

The [DiLoCo family](https://github.com/empero-org/intelligence-archive/tree/main/diloco-family) note covers low-communication training on loosely connected islands, and the [merging-inspired aggregation](https://github.com/empero-org/intelligence-archive/tree/main/merging-distributed-aggregation) note covers using merging inside the outer step. This note covers the broader **decentralized and federated** setting: training or adapting large language models across participants that may be geographically separated, unreliable, heterogeneous, permissionless, or unwilling to share their data. The recurring themes are communication under limited/intermittent links, churn and stragglers, data heterogeneity or non-IID shards, data-ownership constraints, and whether the final model or a set of experts can be assembled without centralized joint training.

## Method map

| System / method | Setting and main idea | Source | Reported scale / qualification |
| --- | --- | --- | --- |
| INTELLECT-1 / PRIME | 10B-parameter model trained by a global community; hybrid DiLoCo-FSDP2, custom int8 all-reduce, fault-tolerant process groups | Jaghouar et al., [arXiv:2412.01152v1](https://arxiv.org/abs/2412.01152v1) | 10B model, 1T tokens, up to 14 concurrent nodes across 3 continents and 30 providers (whitelisted contributors, dynamic joining/leaving); 83–96% compute utilization, 36.2–41.4% MFU; 400× bandwidth reduction vs data parallel reported |
| Covenant-72B | 72B model pretrained by permissionless peers over the internet, using SparseLoCo and a live blockchain protocol | Lidin et al., [arXiv:2603.08163v2](https://arxiv.org/abs/2603.08163v2) | 72B model, ~1.1T tokens, open permissionless participation; competitive with centralized models in the reported comparison |
| Go With The Flow (GWTF) | Crash-tolerant decentralized training; a flow algorithm routes microbatches to maximize progress under churn and instability | Blagoev et al., [arXiv:2509.21221v1](https://arxiv.org/abs/2509.21221v1) | GPT-like/LLaMA-like models; 5×A4000 testbed emulating 10 locations and churn; up to 45% training-time reduction in the emulated setup |
| SPICE | Sparse parameter gossip with error feedback and corrected absolute endpoints; Nesterov outer acceleration | Cagnasso et al., [arXiv:2611.23053v1](https://arxiv.org/abs/2611.23053v1) | 134M/2.70B tokens (R=8–128), 551M/11.01B tokens, and 7B MoE/26B tokens (8 replicas); lower validation loss than evaluated dense decentralized baselines with less data; throughput under bandwidth caps |
| FlexOlmo | Mixture-of-experts with independently trained experts on closed datasets; router-embedding concatenation for inference-time opt-in/out | Shi et al., [arXiv:2507.07024v4](https://arxiv.org/abs/2507.07024v4) | Up to 37B total/20B active MoE; 31 downstream tasks; 41% relative improvement reported; beats prior merging by 10.1% on average; closed sets are simulated in FlexMix; data can be excluded at inference |
| FoMoE | Federation of MoEs: partition expert layers across sites; skip tokens routed to non-resident experts | Sani et al., [arXiv:2606.19025v2](https://arxiv.org/abs/2606.19025v2) | Up to 1.42× communication reduction over efficient baselines and 45.44× over DDP; up to 1.4× throughput; stable routing; projects to 100B via modeling |
| SparseLoCo + pipeline compression | Combine low-bandwidth pipeline model parallelism with sparse pseudo-gradient exchange | Obeidi et al., [arXiv:2601.02360v1](https://arxiv.org/abs/2601.02360v1) | 178M–1B models; selective (heterogeneous) activation compression improves the loss–communication tradeoff |
| FedSubMuon | Communication-efficient federated LLM fine-tuning via structured subspace Muon | Chen et al., [arXiv:2609.06073v1](https://arxiv.org/abs/2609.06073v1) | Llama-1B/Qwen-4B on Dolly-15K; closest baseline needs 5.5×/1.4× more total communication in the reported comparison |
| Potara / FedFiOT (cross-ref) | Federated-local model merging for personalization; Fisher-weighted optimal transport for one-shot/few-round FL | [merging-distributed-aggregation](https://github.com/empero-org/intelligence-archive/tree/main/merging-distributed-aggregation) | Post-training/federated-learning scale; see the companion note |

## 1. Internet-scale existence proofs

### INTELLECT-1

The INTELLECT-1 report describes a **10B-parameter** model trained on **1T tokens** with up to **14 concurrent nodes distributed across 3 continents**, contributions from **30 independent compute providers**, and dynamic joining/leaving. It reports **83–96% compute utilization** and **36.2–41.4% model FLOPs utilization** in that setup. The PRIME framework provides the fault-tolerant infrastructure: an ElasticDeviceMesh for dynamic global and local process groups, live checkpoint recovery kernels, and a hybrid DiLoCo-FSDP2 implementation. Using DiLoCo and a custom int8 all-reduce, the report claims a **400× reduction in communication bandwidth** compared with traditional data-parallel training while delivering comparable performance.

This is an existence proof that globally distributed pretraining can produce a meaningful 10B model with dynamic participation from whitelisted compute providers. Caveats: 10B is small relative to frontier models; the report is a technical report with its own infrastructure and evaluation; “400×” is relative to a particular data-parallel baseline; and compute utilization/MFU figures are self-reported. Unlike Covenant-72B, INTELLECT-1 is not described as permissionless.

### Covenant-72B

Covenant-72B ([arXiv:2603.08163v2](https://arxiv.org/abs/2603.08163v2)) goes further in model scale: a **72B** LLM pre-trained on approximately **1.1T tokens** by a globally distributed run that allowed **open, permissionless participation** supported by a live blockchain protocol. It uses **SparseLoCo** (see [diloco-family](https://github.com/empero-org/intelligence-archive/tree/main/diloco-family)) and supports peers joining and leaving freely. The report describes it as the largest collaborative globally distributed pre-training run to date in both compute and model scale, and reports performance competitive with fully centralized models trained on similar or higher compute budgets.

Caveats: this is a report, not an independent replication; “competitive with centralized” depends on the baseline and evaluation suite; and permissionless participation introduces trust, verification, and incentive questions that are not solved by the optimization algorithm alone.

## 2. Churn, heterogeneity, and unreliable links

**Go With The Flow (GWTF)** targets crash-tolerant decentralized training on heterogeneous clients that volunteer resources. It addresses node churn (clients joining/leaving at any time) and network instability through a decentralized flow algorithm that routes microbatches to maximize the number of microbatches trained with the lowest delay. Its evaluation uses a private 5×RTX A4000 cluster whose GPUs host logical nodes, with 10 geographic locations, 50–500 Mb/s bandwidth limits, added latency, and node joins/crashes emulated rather than deployed on a real wide-area testbed. In that setup it reports up to **45% training-time reduction** under heterogeneous clients and 10% crash rates, compared with SWARM. Its focus is scheduling and routing under churn, not the learning rule alone.

**SPICE** combines sparse parameter gossip with error feedback for LLM pretraining across geographically distributed resources. The problem with naive compressed gossip is that replicas evolve from different models: a compressed update relative to the sender's model cannot be applied directly to a receiver's model, and changing peers breaks cached reconstructions. SPICE instead transmits corrected absolute parameter values at selected coordinates, which any receiver can interpret without a persistent reconstruction cache. It uses chunked Top-k sparsification + error feedback + Nesterov outer acceleration. It reports lower validation loss than evaluated dense decentralized baselines while transmitting less data across a **134M model/2.70B tokens with R=8–128 replicas**, a **551M model/11.01B tokens (R=8–32)**, and a **7B MoE/26B tokens (8 replicas)**. It also reports reduced end-to-end training time across several bandwidth caps compared with dense GASLoC and DDP, and retaining most throughput under transient bandwidth reductions.

**Heterogeneous low-bandwidth pretraining** ([arXiv:2601.02360v1](https://arxiv.org/abs/2601.02360v1)) studies combining SparseLoCo with pipeline model parallelism and activation/activation-gradient compression. The setting is mixed: some participants host full replicas on high-bandwidth links, while resource-limited participants form pipeline-parallel replicas with compressed inter-stage communication. Across 178M–1B models, the paper finds that activation compression composes with SparseLoCo at modest cost, and selective (heterogeneous) compression consistently improves the loss–communication tradeoff relative to compressing all replicas, especially at aggressive compression ratios.

**FedSubMuon** ([arXiv:2609.06073v1](https://arxiv.org/abs/2609.06073v1)) is a federated fine-tuning method rather than pretraining, but it is a useful example of the same communication pressure in the federated adaptation setting. It applies Muon within shared structured subspaces and uploads compact coefficient matrices instead of full layer-size updates and optimizer state. In instruction-tuning/math experiments, FedSubMuon-GT reports the best overall accuracy on four of five dataset–model pairs, while FedSubMuon performs best under all matched communication budgets; on Dolly-15K, the closest communication baseline needs 5.5× (Llama-1B) and 1.4× (Qwen-4B) more total communication in the reported comparison.

## 3. Data sovereignty and architecture-level federation

### FlexOlmo

FlexOlmo ([arXiv:2507.07024v4](https://arxiv.org/abs/2507.07024v4)) asks how to use closed or protected data without sharing it. Each data owner trains its own expert modules (FFNs and router embeddings) starting from a shared public model anchor; the modules are later integrated into a MoE via a novel router-embedding concatenation, with no joint training. At inference, individual experts can be included or excluded, providing strict opt-out guarantees—for example, excluding a GitHub-derived expert at no extra cost.

The reported models are up to **37B total/20B active** parameters on **31 diverse downstream tasks**. FlexOlmo reports an average **41% relative improvement** from adding independently trained experts and outperforming prior model-merging methods by **10.1% on average**. It also reports surpassing a standard MoE trained without data restrictions using the same training FLOPs. The “closed” sets are simulated in the FlexMix corpus rather than real protected datasets; the 41%/10.1% figures are measured on that simulated setup. The design is an architectural alternative to weight merging: instead of averaging independently trained models, it composes them as routed experts. This makes data provenance and opt-out much cleaner, at the cost of changing the architecture and adding router/inference complexity. Code and models are linked by the paper (AllenAI); their licenses are separate from this note and were not audited here.

### FoMoE

FoMoE ([arXiv:2606.19025v2](https://arxiv.org/abs/2606.19025v2)) targets the “full-replica” barrier in cross-site MoE training. DiLoCo-style methods reduce synchronization frequency but still require each site to host a full model replica, which is memory-heavy and leaves WAN communication of full payloads. FoMoE partitions each expert layer across sites and skips tokens routed to non-resident experts during local training, rather than dispatching activations across sites. It reports up to **1.42×** communication reduction over efficient baselines and **45.44×** over DDP via partial expert replication in controlled regimes, up to **1.4×** throughput speedup through the skip-token mechanism, and stable routing in the trained regimes. The evidence is tiered: only proxy-size configurations are trained; larger XL/XXL and 100B-scale numbers are projections from system models, not end-to-end runs. The evaluation assumes homogeneous workers, i.i.d. data partitions, synchronous rounds, and controlled static bandwidth/latency, and does not model asymmetric links, jitter, stragglers, or stale synchronization. Skip-token training is also not equivalent to full-replica or expert-parallel dispatch.

## 4. What the evidence supports—and what is still open

**What is demonstrated:**

- Internet-scale distributed pretraining is feasible beyond toy models: a 10B/1T reported run with whitelisted, dynamically joining providers (INTELLECT-1) and a 72B/1.1T reported run with permissionless participation (Covenant-72B).
- Communication can be reduced by orders of magnitude relative to naive data parallelism through a combination of infrequent synchronization, sparse/quantized updates, and gossip/subgroup exchange.
- Churn and heterogeneous hardware can be handled by scheduling/routing approaches and fault-tolerant process groups, though at the cost of verification, trust, and system complexity.
- Data-sovereign architectures (routed experts trained independently) can compose closed-data experts without sharing raw data and allow inference-time opt-out.
- Sparse gossip and communication-efficient federated fine-tuning are active, improving areas, with new methods appearing through late 2026.

**What is not established:**

- Frontier-scale (hundreds of billions to trillions of parameters, multi-trillion-token) decentralized pretraining. The largest globally distributed pretraining runs here are 72B (Covenant) and 10B (INTELLECT-1); FlexOlmo reaches 37B total/20B active but is an expert-composition MoE rather than a 37B globally distributed dense pretraining run.
- A general quality guarantee: reported results are setup-specific and often compared against a particular centralized baseline with different compute or tuning.
- Security, privacy, and incentive guarantees under truly permissionless participation. Blockchain-based participation in Covenant-72B is one approach; it does not solve every trust or IP problem.
- Whether data-sovereign MoE routing (FlexOlmo/FoMoE) scales to 100B+ with competitive efficiency; FoMoE's 100B numbers are projections, FlexOlmo is evaluated up to 37B/20B-active.
- Generalization of federated fine-tuning results (FedSubMuon, Potara, FedFiOT) to pretraining.

## Practical guidance

For a decentralized/federated pretraining or adaptation report:

1. State the trust model: whitelisted vs permissionless, central coordinator vs peer-to-peer, blockchain/verification if any, and what participants must reveal.
2. Report topology and scale: number and distribution of nodes, bandwidth/latency, hardware heterogeneity, churn/failure rates, and whether numbers are measured or modeled.
3. Report the optimization and aggregation method: local steps, outer optimizer, communication compression (sparsity, bit width, error feedback), gossip topology, and staleness/quorum.
4. Report data heterogeneity: IID vs non-IID, how shards are formed, and whether data is shared or kept local.
5. Report compute and communication accounting: total tokens, wall-clock, total/peak bandwidth, compute utilization, MFU, goodput/uptime if relevant.
6. Evaluate downstream after post-training and, for data-sovereign systems, check opt-out/inclusion behavior explicitly.
7. For trustless/permissionless claims, include verification and failure-mode analysis, not only final model quality.

## Critical reading and limitations

- All results are **author-reported** and not independently replicated for this note. Technical reports and system papers have their own baselines, hardware, and evaluation suites.
- Scale is uneven: INTELLECT-1 is 10B/1T, Covenant-72B is 72B/1.1T; SPICE is 134M/551M/7B-MoE; GWTF evaluates GPT-like/LLaMA-like models in an emulated testbed; FlexOlmo is up to 37B/20B-active on simulated closed sets; FoMoE's trained models are proxy-size and its 100B claims are projections. Claims should not be scaled up without evidence.
- Communication reduction percentages use different baselines (data parallel vs DDP vs DiLoCo vs dense gossip). Compare accounting carefully.
- Fault-tolerant/churn systems involve modeling assumptions (e.g., failure distributions, node availability, bandwidth caps) that may not reflect real deployments.
- Data-sovereign MoE approaches change architecture and inference behavior; they are not drop-in checkpoint averaging. Legal/licensing effects are separate from the technical opt-out mechanism.
- Federated adaptation methods (FedSubMuon, Potara, FedFiOT) are post-training/fine-tuning, not pretraining; their communication and quality results should not be assumed to transfer to pretraining.
- No upstream code, data, weights, checkpoints, or logs are vendored here. Licenses vary; see [PROVENANCE.md](PROVENANCE.md).

## Related notes

- [DiLoCo family overview](https://github.com/empero-org/intelligence-archive/tree/main/diloco-family)
- [DiLoCo systems and resilience](https://github.com/empero-org/intelligence-archive/tree/main/diloco-systems)
- [Merging-inspired distributed aggregation](https://github.com/empero-org/intelligence-archive/tree/main/merging-distributed-aggregation)
- [Local SGD and federated-averaging theory](https://github.com/empero-org/intelligence-archive/tree/main/local-sgd-theory)
- [Checkpoint merging during pretraining](https://github.com/empero-org/intelligence-archive/tree/main/pretraining-checkpoint-merging)
- [Merging across pretraining runs](https://github.com/empero-org/intelligence-archive/tree/main/merging-pretraining-runs)

## Attribution

Cite the individual papers in the method map using the arXiv versions in [PROVENANCE.md](PROVENANCE.md). This note is original synthesis and commentary; it does not relicense any paper, code, data, or model.
