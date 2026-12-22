# DiLoCo and the low-communication outer-optimizer family

*Original synthesis for the Intelligence Archive, 2026-12-22. No upstream code, data, weights, or model artifacts are vendored. See [PROVENANCE.md](PROVENANCE.md) for exact versions, licenses, and verification limits.*

DiLoCo (Distributed Low-Communication) is a family of distributed-pretraining algorithms in which workers train independent model replicas locally for many steps and then synchronize only periodic accumulated updates. It is often described as “local SGD with an outer optimizer”, but the modern variants differ substantially in how they compress, schedule, and aggregate those updates. This note covers the DiLoCo family and its direct low-communication descendants. The broader decentralized/federated landscape (global merging in peer-to-peer training, data-sovereign experts, churn, heterogeneous bandwidth) is in [decentralized and federated pretraining](https://github.com/empero-org/intelligence-archive/tree/main/decentralized-federated-pretraining). Same-trajectory checkpoint averaging is in [pretraining-checkpoint-merging](https://github.com/empero-org/intelligence-archive/tree/main/pretraining-checkpoint-merging).

## The core algorithm

At outer step `t`, a shared parameter vector `theta^(t-1)` is replicated to `K` workers. Each worker `i` performs `H` local inner optimization steps on its data shard `D_i`, producing `theta_i^(t)`. The workers communicate the parameter differences (pseudo-gradients)

```text
Delta^(t) = (1/K) * sum_i (theta^(t-1) - theta_i^(t))
```

The outer optimizer updates the shared parameters

```text
theta^(t) = OuterOpt(theta^(t-1), Delta^(t))
```

and the shared parameters are broadcast to the workers for the next round. In the original DiLoCo, the inner optimizer is AdamW and the outer optimizer is Nesterov momentum. Special cases:

- **Outer optimizer = SGD, H large:** a large-inner-step variant of Federated Averaging (FedAvg).
- **Outer optimizer = SGD, one outer step:** a single model soup/average of locally trained replicas.
- **H = 1, inner optimizer = SGD:** reduces to data-parallel SGD.
- **K = 1:** a single-worker “Lookahead-like” optimizer that can still improve over the base optimizer in non-distributed training.

The algorithm therefore lies at the intersection of distributed optimization, Federated Averaging, and model merging. The pseudo-gradient is a task-vector-like displacement from the shared state; replacing simple averaging of those pseudo-gradients with a merging-inspired aggregation rule is the subject of IsoLoCo (below).

## Method map

| Variant | Main change | Source | Reported scale / qualification |
| --- | --- | --- | --- |
| DiLoCo | Large `H`, inner AdamW, outer Nesterov momentum | Douillard et al., [arXiv:2311.08105v3](https://arxiv.org/abs/2311.08105v3) | 60M/150M/400M Chinchilla-style models on C4; 8 workers; 500× less communication in the reported setup |
| Streaming DiLoCo | Fragment-wise synchronization, compute–communication overlap, 4-bit quantization | Douillard et al., [arXiv:2501.18512v1](https://arxiv.org/abs/2501.18512v1) | Reduces peak bandwidth and blocking; similar quality to data parallelism in the paper's setups |
| DiLoCo scaling laws | Predict loss and optimal hyperparameters as a function of model size, replicas, and token budget | Charles et al., [arXiv:2503.09799v1](https://arxiv.org/abs/2503.09799v1) | 9 sizes from 35M to 2.4B; predictions checked at 4B and 10B; DiLoCo can outperform data parallelism at matched tokens |
| MuLoCo | Muon inner optimizer for DiLoCo | Thérien et al., [arXiv:2505.23725v3](https://arxiv.org/abs/2505.23725v3) | 150M–3.1B plus 15B validation; better worker scaling and 2–4× larger critical batch size at 3.1B; CC BY-NC-SA 4.0 |
| SparseLoCo | Chunked Top-k sparsification + 2-bit quantization + error feedback replacing outer momentum | Sarfi et al., [arXiv:2508.15706v3](https://arxiv.org/abs/2508.15706v3) | 178M–2B dense and 645M/A273M MoE; up to 97–99% sparsity; lower loss than dense DiLoCo in reported tables |
| IsoLoCo | Iso-C merging-inspired aggregation with Nesterov momentum | Horoi et al., [arXiv:2607.03011v1](https://arxiv.org/abs/2607.03011v1) | 178M/512M/1B; up to 128 workers; gains over DiLoCo grow with worker count |
| DiLoCoX | Pipeline parallelism + dual optimizer policy + one-step-delay overlap + adaptive compression | Qi et al., [arXiv:2506.21263v1](https://arxiv.org/abs/2506.21263v1) | 107B model over a 1 Gbps network; 357× speedup vs AllReduce reported |
| NoLoCo | No collectives; implicit synchronization via a Nesterov variant and partial averaging in random subgroups | Kolehmainen et al., [arXiv:2506.10911v2](https://arxiv.org/abs/2506.10911v2) | Up to 4% better final perplexity and up to 4× faster wall-clock than DiLoCo in reported settings |
| Decoupled Momentum | DCT splits momentum into high/low frequency; only high-frequency components synchronized | Nedelkoski et al., [arXiv:2510.03371v1](https://arxiv.org/abs/2510.03371v1) | Up to 16× less communication than DiLoCo at H=128, at a reported 2.5% perplexity increase; transformers and CNNs |
| Decoupled DiLoCo | Fully asynchronous learners + central syncer; minimum quorum, grace window, token-weighted merging | Douillard et al., [arXiv:2604.21428v1](https://arxiv.org/abs/2604.21428v1) | Modeled up to millions of simulated chips; high goodput/uptime; comparable quality in reported dense/MoE setups |
| Factored Gossip DiLoCo | Non-blocking and blocking gossip mixing in place of exact all-reduce | Koneputugodage et al., [arXiv:2606.22768v1](https://arxiv.org/abs/2606.22768v1) | Up to billion-parameter models in low-bandwidth settings; more robust to failures |
| GASLoC | Decentralized local SGD + sparse randomized peer communication + outer momentum | Cagnasso et al., [arXiv:2606.11081v1](https://arxiv.org/abs/2606.11081v1) | Competitive with DiLoCo at H=30; outperforms decentralized baselines at H=1; gains under bandwidth heterogeneity |
| HeLoCo | Direction-aware correction for asynchronous DiLoCo under data/device heterogeneity | Asif et al., [arXiv:2606.00271v1](https://arxiv.org/abs/2606.00271v1) | Up to 7.5% fixed-token, 3.3% fixed-wall-clock, 22.1% severe-heterogeneity gains over relevant baselines |
| MoE DiLoCo routing study | Controlled study of routing stability under infrequent synchronization | Xin, [arXiv:2612.01273v1](https://arxiv.org/abs/2612.01273v1) | 78M MoE (17M active), 35 runs; routers 94–97% aligned late; MoE layers should sync with shared layers |
| Scheduling study | Workload-aware DiLoCo sync scheduling for shared serving infrastructure | Twelftree et al., [arXiv:2607.02544v1](https://arxiv.org/abs/2607.02544v1) | vLLM sidecar replay; SLO violations 6.54% → 5.09% with burst forecasting; introduces a calibration protocol |
| SNOO | Step-K Nesterov outer optimizer in non-distributed training | Kallusky et al., [arXiv:2510.15830v1](https://arxiv.org/abs/2510.15830v1) | 1.5–2.5× compute factor gains up to 1e23 FLOPs; shows a large part of single-worker DiLoCo's benefit comes from Nesterov on pseudo-gradients |
| GPA | Generalized Primal Averaging; single-worker DiLoCo and Schedule-Free unified | Defazio et al., [arXiv:2512.17131v3](https://arxiv.org/abs/2512.17131v3) | 8.71%/10.13%/9.58% step speedups over AdamW on Llama-160M/1B/8B; ViT 7%/25.5%; lower memory |
| Outer-optimizer theory | Learning rates, momentum, acceleration for Local SGD | Khaled et al., [arXiv:2509.10439v3](https://arxiv.org/abs/2509.10439v3) | Theory plus language-model experiments; outer LR can exceed 1 and trades error against noise |
| Local SGD time-complexity theory | Time complexity with computation and communication costs | Fradin et al., [arXiv:2509.23207v1](https://arxiv.org/abs/2509.23207v1) | Canonical Local SGD can be time-suboptimal; Dual/Decaying Local SGD and Hero SGD close the gap |
| Downstream caution | DiLoCo wrapper on the open nanochat pipeline | Acker et al., [arXiv:2511.13761v1](https://arxiv.org/abs/2511.13761v1) | Stable pretraining but worse MMLU/GSM8K/HumanEval after mid-training/SFT; DDP recovery failed in the reported setup |

## What the evidence says

### 1. DiLoCo's original result: communication reduction without quality loss

The original DiLoCo paper trains 60M, 150M, and 400M Chinchilla-style decoder-only models on C4. It compares a 150M model pretrained for 24,000 steps and then trained for another 64,000 steps under several baselines: standard data parallelism, an 8× larger batch with data parallelism, microbatching, and 8× more updates. With 8 workers and H=500 inner steps, DiLoCo is reported to communicate **500× less** than the data-parallel baseline while reaching a final perplexity of **15.02**, versus **15.30** for the 8×-batch data-parallel and microbatching baselines. An 8×-updates baseline reached **14.72**, i.e. better perplexity with more compute/time; DiLoCo's claim is lower perplexity than the 8×-batch baselines at the same wall-clock and far less communication. The paper also reports robustness to non-i.i.d. worker data, synchronization frequency, and island failures. These are single-paper, small-scale results; the protocol pretrains a model for 24,000 steps first and then compares continuation runs.

### 2. Scaling laws

Charles et al. fit scaling laws for DiLoCo and data parallel training over nine model sizes from **35M to 2.4B** parameters and multiple replica counts, then test predictions at **4B and 10B**. They report that DiLoCo scales predictably and robustly with model size, can outperform data-parallel training at the same token budget in many settings, and has a larger optimal batch size. This is the strongest evidence that DiLoCo is not merely a small-model communication trick. Caveats: the laws are fitted to the authors' particular data/model setup; the largest direct runs are 4B/10B, not 100B+; and the comparison is under a fixed compute/token budget rather than a full wall-clock/price model.

### 3. Inner optimizer and pseudo-gradient quality

**MuLoCo** changes the inner optimizer from AdamW to Muon. The paper's hypothesis is that Muon's orthonormalized steps produce more directionally aligned pseudo-gradients, so averaging across workers degrades less as worker count grows. Reported results:

- across 150M, 416M, 914M, 1.76B, and 3.1B models, MuLoCo outperforms DiLoCo and, for `K > 2`, beats DiLoCo even after normalizing by each method's data-parallel baseline;
- at 3.1B, MuLoCo's critical batch size is reported to be **2–4× larger** than DiLoCo's;
- at 15B, `K=16` MuLoCo nearly matches single-worker performance, and `K=1` MuLoCo matches the best baseline while using a 16M-token batch;
- MuLoCo is reported to remain compatible with quantization, partitioned/streaming communication, and long synchronization intervals, and to have lower memory complexity than DiLoCo.

MuLoCo is licensed **CC BY-NC-SA 4.0**; that is a rights caveat for reuse, not a blocker for citing or summarizing the paper here.

**SNOO** and **GPA** complicate the attribution of DiLoCo's benefit. SNOO shows that in non-distributed training, applying Nesterov momentum to the pseudo-gradient (Step-K Nesterov) gives 1.5–2.5× compute-factor gains up to `1e23` FLOPs, with improvements growing with model size. GPA unifies single-worker DiLoCo and Schedule-Free-style averaging and reports step speedups over AdamW on Llama-160M/1B/8B and ViT, with reduced memory overhead relative to the two-loop DiLoCo structure. Together they suggest that part of DiLoCo's single-worker behavior is an outer-optimizer effect, not purely a distributed-communication effect. This matters when comparing “DiLoCo vs data parallel” and “Nesterov outer optimizer vs AdamW”.

### 4. Compression: sparsify the pseudo-gradient, not just the frequency

**SparseLoCo** observes that naively combining Top-k sparsification with DiLoCo's outer momentum degrades performance, and that error feedback can act as a local approximation to outer momentum. It replaces global outer momentum with a per-worker error-feedback accumulator and uses chunked Top-k plus 2-bit quantization. In a 512M model trained on 10B tokens with 8 workers and H=15, its reported Table 1 comparison is:

| Method | Density | Loss | Pseudo-gradient size | Syncs | Quantization |
| --- | ---: | ---: | ---: | ---: | --- |
| AdamW DDP | 100% | 2.69 | 1.02 GB | 2445 | 16-bit |
| DiLoCo (H=15) | 100% | 2.76 | 512.40 MB | 163 | 8-bit |
| SparseLoCo (H=15) | 0.78% | 2.79 | 5.45 MB | 163 | 2-bit |
| SparseLoCo (H=15) | 3.12% | 2.70 | 17.21 MB | 163 | 2-bit |

At about 3.1% density (roughly 97% sparsity), SparseLoCo reports a slightly better loss than dense DiLoCo while communicating about 17 MB instead of 512 MB per sync. The paper reports the same direction across 178M–2B dense models, a 645M/A273M MoE model, more workers, and longer intervals. Caveats: 10B tokens and 512M models are small by frontier standards; the comparison is to a particular dense DiLoCo configuration; and the 2-bit/chunked implementation details matter.

**Streaming DiLoCo** reduces peak bandwidth and blocking through fragment-wise synchronization, overlapping communication with computation, and 4-bit quantization of outer gradients. It reports strictly better results than original DiLoCo and quality similar to data parallelism in its setups. **Decoupled Momentum** goes further by treating momentum as a signal, decomposing it with a discrete cosine transform, and synchronizing only high-frequency components every H steps; it reports up to 16× less communication than DiLoCo at H=128, at a reported 2.5% perplexity increase (and a 3000× reduction vs DDP at 6% perplexity increase). **Decoupled DiLoCo** makes the whole loop asynchronous across independent learners, using a central syncer with a minimum quorum, an adaptive grace window, and token-weighted merging; it reports comparable quality to data parallelism across scales and dense/MoE setups, with modeled (not physically run) clusters up to millions of chips showing high goodput and uptime.

### 5. Merging-inspired aggregation: IsoLoCo

IsoLoCo ([arXiv:2607.03011v1](https://arxiv.org/abs/2607.03011v1)) makes the relationship to model merging explicit: with SGD as the outer optimizer, DiLoCo's pseudo-gradient aggregation is algebraically a task-arithmetic merge of the local models relative to the shared starting point, applied iteratively. The paper benchmarks several merging rules as drop-in outer aggregators. In its Table 1 for 178M models with 8 workers and H=30:

| Aggregation | Validation loss |
| --- | ---: |
| AdamW data parallel | 2.881 |
| DiLoCo SGD | 2.990 |
| + TIES | 2.997 |
| + DARE | 2.993 |
| + TSV-M | 3.160 |
| + Iso-C | 2.929 |
| + Iso-CTS | 2.986 |

Sparsity-based merging (TIES/DARE) did not improve over DiLoCo SGD and degraded with higher sparsity; **Iso-C** (isotropic merging, [arXiv:2502.04959v3](https://arxiv.org/abs/2502.04959v3)) was the strongest merging-based aggregator. The authors then propose **IsoLoCo**, which adds Nesterov momentum to Iso-C-style aggregation. Reported results:

- at 178M, IsoLoCo's improvement over DiLoCo grows from **0.027 loss** at `R=1` (about 0.9%) to **0.195** at `R=128` (about 5.8%);
- at 512M, it grows from **0.041** (1.6%) at `R=1` to **0.147** (5.1%) at `R=64`;
- at 1B with `R=8, H=30`, IsoLoCo reports **2.421** vs **2.450** for DiLoCo (1.2%);
- a fast Newton–Schulz implementation replaces SVD, giving roughly 15% end-to-end speedup with about 0.45% loss degradation;
- IsoLoCo composes with a Muon inner optimizer and achieves the lowest validation loss among the compared methods for `R ≥ 32`; with an AdamW inner optimizer it matches or surpasses MuLoCo at high worker counts at a fraction of the orthogonalization cost;
- a directional analysis suggests most of the gain comes from clipping high singular values down to the mean rather than boosting low ones.

Limits stated by the authors: no empirical evaluation beyond 1B parameters, beyond dense Transformers (no MoE or efficient-attention variants), or beyond language modeling; no convergence proof for merging-based outer steps; and the orthogonalization has real compute cost. The paper is a strong proof of concept that merging research can improve distributed optimization, not a frontier-scale validation.

### 6. Below the all-reduce: decentralized, gossip, asynchronous, and heterogeneous

Several variants drop the global collective entirely or relax synchronization:

- **GASLoC** generalizes DiLoCo to gossip-based decentralized training with sparse randomized peer communication and an outer momentum mechanism. It reports outperforming evaluated decentralized baselines in the single-local-step setting, staying close to DiLoCo at H=30 while avoiding global collectives, and gaining under a bandwidth-straggler model. Theory shows outer momentum can improve the communication-complexity dependence from the spectral gap `chi` to `sqrt(chi)`.
- **NoLoCo** removes collectives altogether and implicitly synchronizes weights via a Nesterov variant with partial averaging inside randomly selected subgroups. It reports up to 4% better final perplexity and up to 4× faster wall-clock than DiLoCo across worker counts, model sizes, and bandwidths.
- **Factored Gossip DiLoCo** factorizes synchronization into a non-blocking mixing step that overlaps computation and a blocking mixing step that tightens agreement. It reports 1.5B-parameter, 8-worker training runs, comparable training progress, and better robustness to failures; its compute-utilization numbers and 1T-token wall-clock estimates (for example 16 vs 29 weeks at 200 Mbps) come from a simulator rather than measured end-to-end runs.
- **HeLoCo** targets asynchronous DiLoCo with stale updates under non-IID data and heterogeneous devices. It uses outer momentum as a reference direction and selectively corrects incoming pseudo-gradients. On multilingual training with heterogeneous workers, it reports up to 7.5% improvement over asynchronous DiLoCo baselines at a fixed token budget, 3.3% at a fixed wall-clock budget, and 22.1% over the synchronous baseline under severe heterogeneity.
- **Decoupled DiLoCo** targets availability: each learner runs independently, a central syncer combines fragments asynchronously, and a minimum quorum plus adaptive grace window avoids waiting for stragglers. It reports comparable downstream quality to data parallelism in its experiments and a modeled availability advantage at very large chip counts.

### 7. MoE routing and system scheduling

**Distributed MoE Pretraining with DiLoCo** (Xin, [arXiv:2612.01273v1](https://arxiv.org/abs/2612.01273v1)) is a controlled 35-run study on a 78M-parameter MoE (17M active, 8 experts, top-2 routing) trained on FineWeb-Edu, simulating 2 or 4 workers on one T4. Main findings:

- the MoE-specific validation-loss penalty of infrequent sync is small (**0.02–0.03** above a dense control of the same active size) and did not grow from H=16 to H=256;
- routers stay aligned: late in training, workers choose the same experts for **94–97%** of tokens; merging keeps load balance and expert specialization;
- the real failure is syncing the MoE layers less often than the shared layers: even though experts are about 72% of parameters, this raised validation loss by up to **0.95**;
- router-focused fixes (syncing the router more often, token-count weighting, changing how the balancing bias is merged) made no measurable difference in this study.

The practical rule from that paper: keep MoE layers in lockstep with shared layers, and save bandwidth by syncing everything less often. This is a small-scale simulation, not a large MoE pretraining run.

**Not Every Sync Is Safe** ([arXiv:2607.02544v1](https://arxiv.org/abs/2607.02544v1)) studies when an outer sync is worth its system cost on shared serving infrastructure. It emphasizes a matched-random deferral control, because random timing can tie or beat some forecast-free policies. With a one-step EWMA burst forecast, its workload-aware controller reduced SLO violations in vLLM sidecar replay from **6.54% to 5.09%** (8 of 10 seeds, p=0.021); an offline calibrated bound was 4.45% vs 6.26%. This is a system-level scheduling result, not a change to the learning algorithm.

### 8. A cautionary downstream result

The nanochat study ([arXiv:2511.13761v1](https://arxiv.org/abs/2511.13761v1)) wraps the small open nanochat pipeline with DiLoCo and compares against data-parallel training. It reports stable convergence and competitive pretraining loss under DiLoCo, but **worse MMLU, GSM8K, and HumanEval after mid-training and SFT**. It also reports that taking DiLoCo-pretrained weights and running mid/post-training with DDP did not recover the gap, attributing this to representation drift from the local-update/aggregation dynamics. This is one small model/pipeline, but it is an important reminder that pretraining loss parity is not the same as downstream parity after post-training.

## Practical guidance

- **Baseline properly.** Compare DiLoCo-family methods against data parallel at matched tokens/compute, and against the same inner optimizer with a single worker. SNOO/GPA show that outer-optimizer effects can be large even without distribution.
- **Report the full trade-off:** workers `K`, inner steps `H`, outer optimizer and LR, inner optimizer, batch sizes, total tokens, wall-clock, communication volume, and data heterogeneity.
- **Choose compression with care.** SparseLoCo's result depends on error feedback replacing outer momentum; naive Top-k plus outer momentum degraded. 2-bit quantization and chunking details matter.
- **Beware worker-count scaling.** DiLoCo degrades relative to data parallel as `K` increases; IsoLoCo and MuLoCo report better scaling, but at small/medium scale. The largest IsoLoCo result is 1B; MuLoCo reaches 15B; DiLoCoX reports a 107B model over a 1 Gbps network.
- **Treat asynchronous methods as systems algorithms.** Decoupled DiLoCo, HeLoCo, Factored Gossip, and Decoupled Momentum involve staleness, quorum, and scheduling choices that should be evaluated under realistic latency and failure models.
- **Evaluate downstream after post-training**, not only pretraining loss (nanochat caution).
- **For MoE, keep expert layers and shared layers on the same sync schedule** unless you have evidence to the contrary; the reported failure mode is severe.
- **Don't assume DiLoCo is only a communication trick.** Single-worker DiLoCo/SNOO/GPA show real optimizer effects; conversely, the distributed setting introduces staleness, heterogeneity, and failure modes not present in single-worker training.

## Critical reading and limitations

- Most results are **author-reported** and not independently replicated. Small-scale studies (60M–1B) dominate; large-scale evidence is sparse (MuLoCo 15B, DiLoCoX 107B, Decoupled DiLoCo simulations at million-chip scale, Covenant/INTELLECT-1 in the companion note).
- The “DiLoCo beats data parallel” claim depends on the baseline's batch size, learning-rate tuning, and communication model. The original DiLoCo comparison uses an 8×-larger-batch baseline and a 150M model; scaling-law and MuLoCo results extend this but remain setup-specific.
- All methods introduce hyperparameters (outer LR, outer momentum, `H`, compression density, staleness/quorum, etc.). Tuning cost and sensitivity matter; several papers report optimal hyperparameters shifting with `K`, `H`, and model size.
- DiLoCo's theory is incomplete: Local SGD time-complexity and outer-optimizer analyses exist, but IsoLoCo explicitly has no convergence proof, and non-convex deep-network behavior is mostly empirical.
- Communication-reduction numbers are not directly comparable across papers (500× vs data parallel in the original; 16× vs DiLoCo for Decoupled Momentum; 97–99% sparsity in SparseLoCo; “over 100×” in scaling-law verification runs). Compare the baseline and accounting.
- Some methods require significant orthogonalization or state memory (IsoLoCo, MuLoCo, Streaming/Decoupled variants). The reported compute savings should include that overhead.
- Licenses vary; in particular MuLoCo is CC BY-NC-SA 4.0. No upstream code, data, weights, or logs are vendored here.

## Related notes

- [Checkpoint merging during pretraining](https://github.com/empero-org/intelligence-archive/tree/main/pretraining-checkpoint-merging)
- [Merging across pretraining runs](https://github.com/empero-org/intelligence-archive/tree/main/merging-pretraining-runs)
- [Weight-averaging mechanisms](https://github.com/empero-org/intelligence-archive/tree/main/weight-averaging-mechanisms)
- [DiLoCo systems and resilience](https://github.com/empero-org/intelligence-archive/tree/main/diloco-systems): asynchronous, gossip, no-collective, MoE-routing, scheduling, and downstream-failure deep dives.
- [Merging-inspired distributed aggregation](https://github.com/empero-org/intelligence-archive/tree/main/merging-distributed-aggregation): IsoLoCo, single global merging, and federated merging methods.
- [Decentralized and federated pretraining](https://github.com/empero-org/intelligence-archive/tree/main/decentralized-federated-pretraining): internet-scale runs, data-sovereign experts, churn, and sparse gossip.
- [Local SGD and federated-averaging theory](https://github.com/empero-org/intelligence-archive/tree/main/local-sgd-theory): time complexity, outer optimizers, heterogeneous horizons, and delay correction.

## Attribution

Cite the individual papers in the method map using the arXiv versions in [PROVENANCE.md](PROVENANCE.md). This note is original synthesis and commentary; it does not relicense any paper, code, data, or model.
