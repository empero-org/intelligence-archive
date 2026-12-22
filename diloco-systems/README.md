# DiLoCo systems and resilience: asynchrony, gossip, heterogeneity, and downstream drift

*Original synthesis for the Intelligence Archive, 2026-12-22. No upstream code, data, weights, or model artifacts are vendored. See [PROVENANCE.md](PROVENANCE.md) for exact versions, licenses, and verification limits.*

The [DiLoCo family overview](https://github.com/empero-org/intelligence-archive/tree/main/diloco-family) covers the core algorithm, scaling laws, inner-optimizer choices, and pseudo-gradient compression. This note goes deeper on the **systems and resilience** side: what happens when the outer synchronization is fragmented, overlapped, made asynchronous, replaced by gossip, or run across heterogeneous workers and non-IID data; what MoE routing does under infrequent synchronization; how sync scheduling interacts with shared serving infrastructure; and a cautionary downstream result from the nanochat pipeline.

## Method map

| System / method | What it changes | Source | Reported scale / qualification |
| --- | --- | --- | --- |
| Streaming DiLoCo | Synchronize parameter fragments on a schedule; overlap communication with compute; 4-bit quantize outer gradients | Douillard et al., [arXiv:2501.18512v1](https://arxiv.org/abs/2501.18512v1) | Reduces peak bandwidth and worker blocking; quality similar to data parallelism in the reported setups |
| CoCoDC | Delay compensation via Taylor expansion + adaptive fragment transmission for streaming DiLoCo | Zhu et al., [arXiv:2504.17672v1](https://arxiv.org/abs/2504.17672v1) | Up to 21.0% fewer training steps than Streaming DiLoCo in a 4-worker single-server A100 emulation of cross-region training (author-reported) |
| Decoupled Momentum | DCT decomposition of Nesterov momentum; synchronize only high-frequency components every H steps | Nedelkoski et al., [arXiv:2510.03371v1](https://arxiv.org/abs/2510.03371v1) | Up to 16× less communication than DiLoCo at H=128, at a reported 2.5% perplexity increase; transformers and CNNs |
| DiLoCoX | Pipeline parallelism + dual optimizer policy + one-step-delay overlap + adaptive gradient compression | Qi et al., [arXiv:2506.21263v1](https://arxiv.org/abs/2506.21263v1) | Pre-trains a 107B model over a 1 Gbps network; 357× speedup vs AllReduce reported |
| NoLoCo | No collective communication; implicit synchronization via a Nesterov variant and partial averaging in random subgroups | Kolehmainen et al., [arXiv:2506.10911v2](https://arxiv.org/abs/2506.10911v2) | Up to 4% better final perplexity and up to 4× faster wall-clock than DiLoCo in reported setups |
| GASLoC | Decentralized local SGD + sparse randomized peer communication + outer momentum | Cagnasso et al., [arXiv:2606.11081v1](https://arxiv.org/abs/2606.11081v1) | Competitive with DiLoCo at H=30; outperforms decentralized baselines at H=1; spectral-gap theory |
| HeLoCo | Direction-aware correction of stale async pseudo-gradients using outer momentum as a reference | Asif et al., [arXiv:2606.00271v1](https://arxiv.org/abs/2606.00271v1) | Multilingual training with heterogeneous workers and non-IID data; up to 7.5%/3.3%/22.1% gains over relevant baselines |
| Decoupled DiLoCo | Independent asynchronous learners + central syncer; minimum quorum, adaptive grace window, token-weighted fragment merging | Douillard et al., [arXiv:2604.21428v1](https://arxiv.org/abs/2604.21428v1) | Modeled up to 2.4M simulated chips; high goodput and uptime; comparable quality in reported dense/MoE setups |
| Factored Gossip DiLoCo | Factorize synchronization into non-blocking mixing + blocking mixing instead of exact all-reduce | Koneputugodage et al., [arXiv:2606.22768v1](https://arxiv.org/abs/2606.22768v1) | 1.5B/8-worker runs; compute-utilization and 1T-token wall-clock estimates from a simulator; better failure robustness |
| MoE DiLoCo routing study | Controlled study of expert routing under infrequent synchronization | Xin, [arXiv:2612.01273v1](https://arxiv.org/abs/2612.01273v1) | 78M MoE (17M active), 35 runs, 2/4 simulated workers; routers 94–97% aligned late; keep MoE and shared layers in lockstep |
| WA-DiLoCo / calibrated scheduling | Workload-aware sync scheduling for shared serving infrastructure | Twelftree et al., [arXiv:2607.02544v1](https://arxiv.org/abs/2607.02544v1) | vLLM sidecar replay; SLO violations 6.54% → 5.09% with burst forecasting; matched-random calibration protocol |
| nanochat + DiLoCo | DiLoCo wrapper over the open nanochat pipeline | Acker et al., [arXiv:2511.13761v1](https://arxiv.org/abs/2511.13761v1) | Stable/competitive pretraining loss, but worse MMLU/GSM8K/HumanEval after mid-training and SFT; DDP recovery failed in the reported setup |

## Why the systems problem is also an algorithm problem

Synchronous DiLoCo still has a blocking all-reduce-like outer step. That creates three problems:

1. **Peak bandwidth and blocking.** A full-model pseudo-gradient exchange can saturate inter-cluster links and stall workers while waiting. Streaming DiLoCo addresses both: it synchronizes subsets of parameters on a schedule, overlaps communication with compute, and compresses outer gradients to four bits per parameter without reported loss of quality. CoCoDC adds delay compensation and adaptive transmission to reduce the staleness and inconsistency introduced by overlap; it reports up to 21% fewer steps than Streaming DiLoCo in a 4-worker single-server A100 emulation of cross-region training.
2. **Stragglers and failures.** If one island is slow or fails, lock-step training stalls or loses the whole step. Decoupled DiLoCo and Factored Gossip DiLoCo target this directly. NoLoCo removes the global collective entirely.
3. **System accounting.** Token-based comparisons miss checkpoint storage, validation passes, communication volume, accelerator utilization, and goodput. Decoupled DiLoCo explicitly models *goodput* (the fraction of allocated cluster time doing useful work) and *uptime* (the fraction of time the system is stepping). This is a better lens for “is this system actually faster?” than FLOPs or step counts alone.

## Asynchrony, decoupling, and failure tolerance

### Decoupled DiLoCo

Decoupled DiLoCo decomposes the global cluster into `M` independent asynchronous **learners**, each with its own model copy and data shard, and a central **syncer** that asynchronously receives and sends parameter fragments. Learners run local optimizer steps continuously; the syncer merges fragments using an outer optimizer and sends updated fragments back. The merge is not a simple all-reduce:

- a **minimum quorum** of learners is sufficient to perform an outer step, so a failed or slow learner does not block the system;
- an **adaptive grace window** uses available slack to include more learners when they arrive in time, trading network slack for sample efficiency without stalling;
- fragments are merged with **dynamic token-weighted merging**, weighting a learner’s contribution by the number of tokens processed since it last received that fragment (a learner that has done more local work gets more weight).

A learner that misses updates keeps training; when it reconnects, its local state is partially resynchronized without halting the rest of the system. The paper reports comparable downstream performance to data parallel training across model and compute scales for dense and MoE models, on text and multimodal evaluations, and says pre-training with this asynchronous framework did not hinder later post-training.

The resilience evidence is partly **modeled**: the paper simulates clusters up to 2.4M chips under a per-chip mean-time-between-interruptions of one year and reports high goodput/uptime for sufficiently many learners, while real ML experiments are at much smaller physical scale with batch sizes proportionally scaled down. Treat the million-chip numbers as a modeled availability result, not a measured 2.4M-chip training run.

### Factored Gossip DiLoCo

Factored Gossip DiLoCo replaces exact synchronization with approximate mixing/gossip. It factorizes DiLoCo synchronization into:

- a **non-blocking mixing step** that can overlap computation and introduces no staleness, and
- a **blocking mixing step** that tightens agreement.

This yields a tunable trade-off between compute utilization and optimization stability. The paper reports 1.5B-parameter, 8-worker training runs in low-bandwidth settings, with training progress ranging from comparable to closely matching DiLoCo and better robustness to failures. Its compute-utilization numbers and 1T-token wall-clock estimates (for example 16 vs 29 weeks at 200 Mbps, H=100) come from a simulator rather than measured end-to-end runs.

### NoLoCo

NoLoCo removes collective communication entirely. It implicitly synchronizes model weights through a variant of Nesterov momentum that partially averages weights within randomly selected subgroups, without an explicit all-reduce. The paper gives a convergence analysis and empirical language-model results, reporting significantly less communication than FSDP and DiLoCo, up to 4% better final perplexity, and up to 4× faster wall-clock across worker counts, model sizes, and bandwidths. The trade-off is that “no collectives” does not mean “no communication”: random subgroup exchanges and the Nesterov variant are doing the synchronization work.

### GASLoC

GASLoC combines local updates, local (gossip) communication, and an outer momentum mechanism for decentralized LLM pretraining. It communicates locally updated parameters and decouples communication from model updates through momentum. It generalizes DiLoCo: with a complete graph it reduces to a server-style outer optimizer, and with a single local step it is a decentralized FedOpt-style method. The paper proves homogeneous convergence rates, argues that using `k ≤ 2` neighbors can be more communication- and algorithmically efficient than averaging all neighbors, and shows that outer momentum reduces communication complexity from `chi` to `sqrt(chi)` in the spectral-gap sense. Empirically it outperforms evaluated decentralized baselines at H=1, stays competitive with DiLoCo at H=30 while avoiding global collectives, and shows wall-clock gains under a bandwidth-straggler model.

### HeLoCo

HeLoCo targets the combination of **asynchronous** low-communication training, heterogeneous devices, and **non-IID data**. In asynchronous DiLoCo, stale pseudo-gradients computed from outdated model states can point away from the current global direction, especially when workers have different speeds or data. HeLoCo uses the outer momentum as a reference for the current trajectory and selectively corrects incoming pseudo-gradients: aligned components are preserved, directionally conflicting components are corrected. On multilingual language-model training with heterogeneous workers and non-IID data, the paper reports up to 7.5% improvement over asynchronous DiLoCo baselines at a fixed token budget, up to 3.3% over asynchronous momentum look-ahead at a fixed wall-clock budget, and up to 22.1% over the synchronous baseline under severe system heterogeneity. The analysis discusses how staleness, worker speed, and data heterogeneity shape update quality and convergence.

## Scaling to very large models over slow networks

**DiLoCoX** combines pipeline parallelism, a dual optimizer policy, one-step-delay overlap of communication and local training, and adaptive gradient compression. It reports pre-training a **107B-parameter** foundation model over a **1 Gbps** network, with a **357× speedup** over vanilla AllReduce and negligible degradation in convergence. This is one of the few DiLoCo-family results above 100B parameters; it is a system-level framework rather than a drop-in change to the optimizer, and its exact pipeline/dual-optimizer/compression details matter.

## MoE routing under infrequent synchronization

The MoE routing study ([arXiv:2612.01273v1](https://arxiv.org/abs/2612.01273v1)) is a controlled 35-run simulation on a single T4 of a 78M-parameter MoE (17M active, 8 experts per layer, top-2 routing, no shared expert; about 72% of parameters are expert weights) trained on FineWeb-Edu, comparing 2 or 4 workers, H from 16 to 256, two load-balancing methods, and different synchronization splits across shared layers, router, and MoE layers. Four findings:

1. The MoE-specific cost is small and stable: the MoE pays about **0.02–0.03** more validation loss than a dense control of the same active size, and this does not grow from H=16 to H=256.
2. Routers stay aligned: late in training, workers choose the same experts for **94–97%** of tokens; most disagreement is early. Merging keeps load balance and expert specialization.
3. The clear failure is letting MoE layers sync less often than shared layers. Even though experts hold about 72% of parameters, this raised validation loss by up to **0.95** and was worse than syncing everything less often while sending more data.
4. Router-focused fixes—syncing the router more often, token-count weighting, changing how the balancing bias is merged—made no measurable difference in this study.

The practical rule: **keep MoE layers in lockstep with the shared layers, and save bandwidth by syncing everything less often.** This is a small-scale simulation, and the paper is explicit that it does not report wall-clock speedups; larger MoE validation is still needed.

## Synchronization scheduling on shared infrastructure

“Not Every Sync Is Safe” ([arXiv:2607.02544v1](https://arxiv.org/abs/2607.02544v1)) studies a different systems question: when an island-based training job shares hardware with latency-sensitive serving, *when* is an outer sync worth its system cost, and does choosing which windows to defer actually matter? The paper argues that many workload-aware scheduling studies compare against fixed-period baselines without a **matched random deferral** control that inherits the same synchronization budget. Across its stress tests and vLLM sidecar replays, matched random tied or beat every forecast-free policy tested. It then introduces a calibration protocol that identifies the bursty regime where matching random can be beaten, and a workload-aware controller (WA-DiLoCo) with a one-step EWMA burst forecast. In real vLLM sidecar replay, the controller reduced SLO violations from **6.54% to 5.09%** (8 of 10 seeds, p=0.021); an offline, non-deployable calibrated bound was 4.45% vs 6.26%. The main lesson is methodological: report the real-sidecar effect, a no-sync load match, and a matched-random envelope before claiming a scheduling gain.

## Downstream caution: nanochat + DiLoCo

The nanochat study ([arXiv:2511.13761v1](https://arxiv.org/abs/2511.13761v1)) implements DiLoCo as a lightweight wrapper over the open nanochat training loop and compares with data-parallel training. It reports stable convergence and competitive pretraining loss under DiLoCo, but **worse MMLU, GSM8K, and HumanEval after mid-training and SFT**. Using DiLoCo-pretrained weights and then running mid- and post-training with DDP did not recover the gap in the reported setup; the authors attribute this to irreversible representation drift from the local-update/aggregation dynamics. This is one small model and one pipeline, not a general verdict, but it is a direct warning that **pretraining loss parity after low-communication training does not guarantee downstream parity after post-training**.

## Practical guidance

For a DiLoCo systems evaluation, report:

1. the topology and failure model: number of workers/learners, network bandwidth and latency, straggler/failure distribution, and whether numbers are measured, modeled, or simulated;
2. the synchronization mechanism: H, fragment size/schedule, overlap/delay `tau`, quorum size, grace window, staleness, and whether communication is global, gossip, or subgroup-based;
3. the optimization setup: inner/outer optimizer, outer LR/momentum, local batch size, global batch, token budget, and any compression (density, bit width, error feedback);
4. system metrics: total and peak communication, wall-clock, goodput, uptime, and accelerator utilization;
5. quality metrics: pretraining loss, downstream tasks, and post-training results if the pipeline includes post-training;
6. if the model is MoE: the synchronization split between shared layers, router, and expert layers, and routing/load-balance diagnostics.

Useful defaults from the reviewed studies:

- Do not treat synchronous full-model all-reduce as the only option; fragment/overlap and gossip variants can substantially reduce peak bandwidth and blocking, but they add staleness/tuning.
- If you make DiLoCo asynchronous, use a quorum/grace scheme and consider direction-aware correction; stale updates under heterogeneity are the main risk.
- For MoE, keep expert layers on the same sync schedule as shared layers; save bandwidth by syncing all layers less often rather than by desynchronizing experts.
- Use a matched-random control before claiming a scheduling policy helps.
- Evaluate downstream after post-training, not only pretraining loss.

## Critical reading and limitations

- Most results are **author-reported** and not independently replicated. Scale is uneven: MoE routing is 78M; HeLoCo/GASLoC/NoLoCo/Factored Gossip/Decoupled DiLoCo ML experiments are at small-to-billion scale; DiLoCoX reports 107B; Decoupled DiLoCo's largest availability numbers are modeled simulations.
- Decoupled DiLoCo's 2.4M-chip goodput/uptime table is a model under stated assumptions (e.g., per-chip interruption rate), not a physical deployment. The authors say they simulate far more chips than they physically deploy and scale the real batch size proportionally.
- GASLoC's convergence theory is for the homogeneous setting; the heterogeneous bandwidth advantage is empirical. NoLoCo has a convergence analysis but its practical behavior depends on subgroup selection and the Nesterov variant.
- HeLoCo and scheduling results are for particular multilingual/non-IID or vLLM sidecar setups; do not generalize the percentages.
- The nanochat downstream gap is one small pipeline and one model; it is a caution, not proof that all DiLoCo pretraining harms downstream alignment.
- Communication savings and wall-clock gains depend on baselines and hardware. Peaks, totals, and modeled goodput are different metrics.
- No upstream code, data, weights, checkpoints, or logs are vendored here. Licenses vary; see [PROVENANCE.md](PROVENANCE.md).

## Related notes

- [DiLoCo family overview](https://github.com/empero-org/intelligence-archive/tree/main/diloco-family)
- [Merging-inspired distributed aggregation](https://github.com/empero-org/intelligence-archive/tree/main/merging-distributed-aggregation)
- [Decentralized and federated pretraining](https://github.com/empero-org/intelligence-archive/tree/main/decentralized-federated-pretraining)
- [Local SGD and federated-averaging theory](https://github.com/empero-org/intelligence-archive/tree/main/local-sgd-theory)
- [Checkpoint merging during pretraining](https://github.com/empero-org/intelligence-archive/tree/main/pretraining-checkpoint-merging)

## Attribution

Cite the individual papers in the method map using the arXiv versions in [PROVENANCE.md](PROVENANCE.md). This note is original synthesis and commentary; it does not relicense any paper, code, data, or model.
