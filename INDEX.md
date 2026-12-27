# Archive Index

A tree view of the Intelligence Archive with quick explanations of every top-level topic folder.
Each topic is self-contained: start with its linked `README.md`, then check `PROVENANCE.md` for exact source pins, licenses, and verification limits.
For how to search, read, and contribute, see [SKILL.md](SKILL.md) and the [root README](README.md).

> Evidence convention: topic notes are original syntheses. Empirical numbers in them are author-reported or quoted from the cited sources unless a note explicitly says otherwise; they are not independently reproduced by this archive.

## Tree

```text
intelligence-archive/
├── abliteration/
│   └── examples/
├── abliteration-evaluation/
│   └── examples/
├── activation-steering/
├── agentic-environments/
├── ai-in-neuro/
├── block-attention-res/
├── block-recurrent-fbt/
├── byte-level/
├── chorus-ple-ngram-memory/
├── classic-energy-based-models/
├── copy-paste-language-models/
├── count-ngram-precompute/
├── decentralized-federated-pretraining/
├── dense-to-moe/
├── diloco-family/
├── diloco-systems/
├── dosapp/
├── energy-based-fine-tuning/
├── factor-engram/
├── flash-attention-training-backward/
├── galaxy-lm/
│   ├── cuda/
│   ├── include/
│   └── src/
├── generative-diffusion/
│   └── examples/
├── inference-systems/
├── interpretable-weight-space-programming/
├── jepa/
│   └── examples/
├── kernel-benchmarking/
├── kernel-optimization/
├── kernel-profiling-debugging/
│   └── examples/
├── knowledge-distillation/
├── language-model-training/
│   ├── nanogpt-slowrun/
│   ├── nanogpt-speedrun/  (records.csv)
│   └── noise-no-backprop/
├── large-scale-moe/
├── latent-feedback/
│   └── examples/
├── lean-native/
├── linear-attention-evaluation/
│   └── examples/
├── linear-attention-fla-gdn/
│   └── examples/
├── linear-attention-foundations/
├── linear-mode-connectivity/
├── local-inference-measurements/
│   └── data/
├── local-sgd-theory/
├── looped-transformers/
│   └── examples/loop_recurrence_demo.py
├── looped-weight-space-programming/
├── mech-interp-causal/
├── mech-interp-foundations/
│   └── examples/
├── mech-interp-sae/
├── merging-distributed-aggregation/
├── merging-pretraining-runs/
├── mhar-msar/
│   └── examples/
├── mhc-residual/
├── mmview/
├── model-merging/
├── mudd-family/
│   └── examples/
├── muonh-muonc/
├── nanogpt-ngram-precompute/
├── nesterov-policy-optimization/
├── omegaloop/
├── optimization/
├── pivotrl/
├── preference-optimization/
├── pretrain-index/
│   ├── architecture/  (8 categories)
│   ├── data/  (3 categories)
│   ├── evaluation/  (1 category)
│   ├── multimodal/  (4 categories)
│   ├── optimization/  (4 categories)
│   ├── precision/  (1 category)
│   ├── scaling/  (2 categories)
│   └── systems/  (3 categories)
├── pretraining-checkpoint-merging/
├── pretraining-data-mixing/
├── pretraining-data-sanitization/
├── pruning-sparsity/
├── quantization/
├── refusal-mechanisms/
│   └── examples/
├── refusal-removal-methods/
│   └── examples/
├── residual-foundations/
├── residual-stream-expansion/
├── rl-task-generation/
├── rlvr-grpo/
├── rope-and-context-extension/
├── rwkv/
│   └── examples/
├── sadl/
│   └── examples/
├── scaling-laws/
├── sequence-length-curriculum/
├── serving-economics/
├── sparks-weight-space-programming/
├── sparse-attention/
├── speculative-decoding/
├── state-space-models/
├── swa-foundations/
├── swa-systems/
├── synthetic-persona-pretraining/
├── test-time-self-distillation/
├── titans-miras-memory/
├── vision-foundations/
│   └── examples/
├── weight-averaging-mechanisms/
├── weight-space-linear-programming/
├── weightspacebench/
├── wsd-schedule/
└── yoco/
    └── examples/
```

## Topics

Each entry gives the folder's own title and a one- or two-sentence summary drawn from its README.

- [abliteration](abliteration/) — Abliteration — Removing Refusal by Editing Weights. "Abliteration" is the community name for a family of post-hoc, training-free edits that remove a chat model's refusal behavior by projecting a single refusal direction out of the model.
- [abliteration-evaluation](abliteration-evaluation/) — Abliteration Evaluation — What the Edit Costs, and How It Is Measured. What removing a refusal direction costs: capability and safety regressions, evaluation protocols, and how the effect is measured — with every quantitative claim labelled by evidence strength.
- [activation-steering](activation-steering/) — Activation Steering — Pain Axis and Related Methods. Here, activation steering means adding or modifying a direction in a model's residual stream. It is not the same as single-neuron gating or other neuron-specific interventions.
- [agentic-environments](agentic-environments/) — Agentic Environments. Covers SWE-bench, SWE-Gym, SWE-smith, WebArena, OSWorld, and AgentBench, with attention to verifiable rewards and environment construction.
- [ai-in-neuro](ai-in-neuro/) — LLMs in Systems Neuroscience: frontier agents on raw-data analysis benchmarks. An original synthesis of the off policy 'LLMs in Systems Neuroscience' benchmark: frontier coding agents writing custom pipelines for spike inference from calcium movies and 3D two-photon-to-EM neuron matching, with results, ablations, gates, and caveats.
- [block-attention-res](block-attention-res/) — Block Attention Residuals and ResFormer. This note compares two different ideas that are easy to conflate: attention over earlier states across network depth, and residual connections inside a Transformer's value pathway.
- [block-recurrent-fbt](block-recurrent-fbt/) — Block Recurrent Full-Bandwidth Transformer (Block FBT). Block-level latent recurrence for full-bandwidth transformers that allows one forward pass to verify a block of speculative drafts, with reported accuracy, speed, drafter-dependence, and scale caveats.
- [byte-level](byte-level/) — Byte-level models: reading bytes instead of subwords. An original family map of tokenizer-free language models: byte-level BPE, isotropic character models, fixed and dynamic patching, and learned chunking, plus bits-per-byte evaluation pitfalls and the SuperBPE counterpoint.
- [chorus-ple-ngram-memory](chorus-ple-ngram-memory/) — Chorus-PLE and n-gram memory embeddings: a critical comparison. An original critical comparison of Chorus-PLE and related n-gram/memory-embedding methods, separating reported claims from source-verified behavior.
- [classic-energy-based-models](classic-energy-based-models/) — Classic energy-based models for language. Classic sequence-level EBMs assign an energy to a whole sequence or candidate text and may be trained with contrastive or noise-contrastive estimation and sampled with MCMC, Langevin dynamics, or importance sampling.
- [copy-paste-language-models](copy-paste-language-models/) — Copy-Paste Language Models: an explicit copy head beside the LM head. An original synthesis of Copy-Paste Language Models (CPLM): a lightweight copy head beside the LM head that attends over past tokens and marginalizes by token identity, with the gradient-bottleneck explanation, pretraining evidence, and NanoGPT speedrun connection.
- [count-ngram-precompute](count-ngram-precompute/) — COUNT: Offline n-gram count tables for host-memory language models. Before OLMo-core training, COUNT counts token n-grams through order 6 offline, applies stupid-backoff scores, and packs top-K continuations plus 8-bit scores into a host-mmap’ed table.
- [decentralized-federated-pretraining](decentralized-federated-pretraining/) — Decentralized and federated pretraining: internet-scale runs, churn, sparse communication, and data sovereignty. The broader decentralized and federated setting: internet-scale runs, churn, sparse communication, data sovereignty, and heterogeneous low-bandwidth training.
- [dense-to-moe](dense-to-moe/) — Dense to MoE: converting dense checkpoints into mixture-of-experts models. Dense-to-MoE conversion takes an already trained dense Transformer and turns its feed-forward networks (FFNs) into routed experts, instead of training a mixture-of-experts (MoE) model from random initialization.
- [diloco-family](diloco-family/) — DiLoCo and the low-communication outer-optimizer family. DiLoCo (Distributed Low-Communication) is a family of distributed-pretraining algorithms in which workers train independent model replicas locally for many steps and then synchronize only periodic accumulated updates.
- [diloco-systems](diloco-systems/) — DiLoCo systems and resilience: asynchrony, gossip, heterogeneity, and downstream drift. Systems and resilience of DiLoCo-style training: asynchrony, gossip, fragmented synchronization, heterogeneous workers and non-IID data, MoE routing, and downstream drift.
- [dosapp](dosapp/) — DoSA++: one-query, one-scan sparse attention. DoSA++ is a training-free approximate indexer for DeepSeek Sparse Attention (DSA). It folds multi-head indexer scoring into a single screening direction using head-activation frequencies estimated from high-scoring…
- [energy-based-fine-tuning](energy-based-fine-tuning/) — Energy-Based Fine-Tuning (EBFT). Here, EBFT means Energy-Based Fine-Tuning as introduced by Samy Jelassi et al., Matching Features, Not Tokens: Energy-Based Fine-Tuning of Language Models (arXiv:2603.12248v2, 16 March 2026).
- [factor-engram](factor-engram/) — FactorEngram: Factorized N-gram Memory with Basis-Level Gating. FactorEngram uses direct unigram lookup and hashed bigram/trigram lookup to retrieve coefficients over a shared learned dictionary.
- [flash-attention-training-backward](flash-attention-training-backward/) — FlashAttention and Its Training Backward Pass. Original coverage of IO-aware exact attention and its training backward pass: what is saved and recomputed, the FlashAttention-1/2/3 progression, and implementation pitfalls.
- [galaxy-lm](galaxy-lm/) — Galaxy-LM — Native CUDA 8 GB VRAM Looped + Sparse-Grid Language Model. An original C/C++ and CUDA research implementation combining Local+Global attention, all-layer looping, per-layer INT8 sparse grids, and a compact 8 GB VRAM training stack.
- [generative-diffusion](generative-diffusion/) — Generative image models and diffusion. A generative image system is not one algorithm with many synonymous names. Its training target, noise or probability path, representation space, network backbone, sampler, and conditioning mechanism can be chosen…
- [inference-systems](inference-systems/) — Inference systems — scheduling, KV cache, and decoding. Continuous, or iteration-level, batching rebuilds the active batch after each forward pass and admits requests as capacity becomes available.
- [interpretable-weight-space-programming](interpretable-weight-space-programming/) — Interpretable Weight-Space Programming (iWSP). iWSP uses an LLM agent to construct models by explicitly writing weights and features in code, without gradient-based training.
- [jepa](jepa/) — JEPA: self-supervised predictive representation learning. A joint-embedding predictive architecture (JEPA) learns by making one part of an input useful for predicting another part in learned latent space.
- [kernel-benchmarking](kernel-benchmarking/) — Kernel benchmarking and reproducibility. A practical method for evaluating GPU and distributed kernels through explicit measurement contracts — implementation, input, correctness, environment, timing boundary, and statistics — so a speedup is only as general as its setup.
- [kernel-optimization](kernel-optimization/) — Kernel optimization and compilation. This note connects memory movement, tile shape, compiler transformations, and quantized execution. It is an original synthesis of twelve primary-source entries, not a collection of upstream benchmarks.
- [kernel-profiling-debugging](kernel-profiling-debugging/) — Kernel profiling and debugging. Original research guide connecting performance profiling with correctness debugging across PyTorch, NVIDIA profilers, compiler diagnostics, sanitizers, and race checks.
- [knowledge-distillation](knowledge-distillation/) — Knowledge distillation for language models: logits, features, sequences, and on-policy training. Training-time knowledge distillation for language models: logit, feature, sequence, on-policy, reasoning, self-distillation, and pretraining logit distillation, with divergence and recovery caveats.
- [language-model-training](language-model-training/) — Language Model Training Benchmarks. This umbrella groups benchmark definitions, fixed setups, records, and caveats for related language-model training experiments. It does not imply that the benchmarks have identical rules.
- [large-scale-moe](large-scale-moe/) — Large-scale MoE serving — EP, MLA, parallelism, capacity, and interconnects. MoE serving at scale: expert parallelism, multi-head latent attention, parallelism and capacity trade-offs, memory accounting, and interconnect costs.
- [latent-feedback](latent-feedback/) — Latent feedback for language models. Here latent feedback means feeding a continuous hidden state from one autoregressive position into the computation of a later position. It is an architecture, training, and serving family—not one standardized algorithm.
- [lean-native](lean-native/) — lean-native: a formally verified optimizing compiler backend for Lean 4. An original synthesis of the lean-native formally verified optimizing compiler backend for Lean 4: LNIR0 IR, kernel-checked passes, the line-locked trusted base, the 16-bit split SIMD proof, and prototype-versus-main benchmark status.
- [linear-attention-evaluation](linear-attention-evaluation/) — Linear-attention variants: evaluation, scaling, and serving. Linear attention is a family of token-mixing mechanisms, not a single architecture or a guarantee of lower end-to-end cost.
- [linear-attention-fla-gdn](linear-attention-fla-gdn/) — FlashLinearAttention, DeltaNet, and Gated Delta Networks. Maps the FlashLinearAttention (FLA) ecosystem, the delta-rule family, and closely related state-space and gated-linear designs, separating recurrent inference, chunkwise training, and fused kernels.
- [linear-attention-foundations](linear-attention-foundations/) — Foundations of linear attention and gated recurrent sequence models. The topic is kernelized linear attention and recurrent associative memory, together with gated and delta-rule variants.
- [linear-mode-connectivity](linear-mode-connectivity/) — Linear mode connectivity and symmetry alignment for independent checkpoints. Same-base fine-tunes usually share a basin: the coordinate system is inherited from the pretrained model, so checkpoint merging and cross-run merging can often average weights directly.
- [local-inference-measurements](local-inference-measurements/) — Qwen3.5-9B (Q4_K_M) inference on a free Colab Tesla T4 — firsthand measurements. Firsthand, single-session latency and throughput measurements of Qwen3.5-9B (Q4_K_M) on a free Colab Tesla T4, with raw evidence limits noted.
- [local-sgd-theory](local-sgd-theory/) — Local SGD and federated-averaging theory: time complexity, outer optimizers, heterogeneous horizons, and overlap. This note covers the optimization theory behind low-communication distributed training. Local SGD and Federated Averaging (FedAvg) are the conceptual ancestors of DiLoCo: workers take local steps and periodically…
- [looped-transformers](looped-transformers/) — Looped and recurrent transformers. Depth-recurrent or looped transformers reuse a shared block across iterations for the same token, increasing computation without adding a corresponding number of unique parameters.
- [looped-weight-space-programming](looped-weight-space-programming/) — Looped Weight-Space Programming. The project describes hand-written, repeatedly applied transformer blocks for algorithmic tasks.
- [mech-interp-causal](mech-interp-causal/) — Causal methods and evaluation in mechanistic interpretability. This note is an original synthesis of causal intervention methods used in mechanistic interpretability and of the evaluation problems they raise.
- [mech-interp-foundations](mech-interp-foundations/) — Foundations of Mechanistic Interpretability. How mechanistic interpretability explains model computation: features, circuits, superposition, and the methods used to probe them, with evaluation cautions.
- [mech-interp-sae](mech-interp-sae/) — Scalable sparse autoencoders and automated mechanistic interpretability. This note is an original research synthesis about scaling sparse dictionary learning and automating the interpretation of its features.
- [merging-distributed-aggregation](merging-distributed-aggregation/) — Merging-inspired aggregation in distributed and federated training. This note is about the two-way street between model merging and distributed/federated training.
- [merging-pretraining-runs](merging-pretraining-runs/) — Merging across pretraining runs: data mixtures, trajectories, continual-pretraining experts, and independent checkpoints. The harder merging case across runs and branches: nearby data mixtures, forked mid-training trajectories, continual-pretraining experts, and fully independent pretraining runs.
- [mhar-msar](mhar-msar/) — MHAR and MSAR: residual and depth-attention methods. This note compares two residual-attention designs and places them beside the older residual, dense-connection, and multi-stream families. It is a research synthesis, not a reproduction of any model or benchmark.
- [mhc-residual](mhc-residual/) — mHC and residual-stream stabilization. This note surveys mHC and nearby methods for controlling residual-stream signal, gradients, initialization, and training cost. It is an original synthesis, not a reproduction of any training run.
- [mmview](mmview/) — MMView: multiview ensembles for multimodal tabular learning. An original synthesis of MMView (Yandex Research): multiview ensembles for multimodal tabular learning that mix fine-tuned LoRA views with frozen encoder layers to counter memorization, with MulTaBench results and compute-accuracy trade-offs.
- [model-merging](model-merging/) — Model merging: task arithmetic, interference resolution, and coefficient search. Plain task-vector weight merging combines several fine-tunes that share a common base into a single checkpoint of the same size, without further training; that same-size, no-further-training, shared-base description…
- [mudd-family](mudd-family/) — MUDD, MUDDFormer, and the Limette/Limite name check. Separates MUDD and MUDDFormer residual-connection and depth-attention designs, and checks the Limette/Limite naming against primary sources.
- [muonh-muonc](muonh-muonc/) — MuonH and MuonC: norm projection versus corrected weight decay. Compares MuonH (Muon wrapped in Hyperball norm projection) and MuonC (Muon with corrected weight decay), with paper pins and implementation caveats.
- [nanogpt-ngram-precompute](nanogpt-ngram-precompute/) — NanoGPT n-gram precompute: what is actually cached. A corrective note on n-gram precomputation in the modded-nanogpt speedrun: there is no dataset-wide off-clock n-gram table; the hashed embedding table is learned during the timed run.
- [nesterov-policy-optimization](nesterov-policy-optimization/) -- Nesterov Policy Optimization: a moving-anchor mirror-descent objective for off-policy RL. A Policy Mirror Descent update against a Nesterov-updated anchor of the learner's parameters, a ratio-free variance objective, and reported stale-rollout results with the forgetting-versus-sharpening decomposition.
- [omegaloop](omegaloop/) — OmegaLoop: scalable deep looping in language models. OmegaLoop builds on the prelude–core–coda looped architecture. The reported model is a 4.8B-parameter mixture-of-experts model with about 0.46B active parameters per token, pretrained on 100B tokens.
- [optimization](optimization/) — Optimization: Muon, zeroth-order methods, and step-efficient training. This note treats optimization as one connected topic: orthogonalized first-order updates, forward-only gradient estimation, activation perturbation, and benchmarks that separate step efficiency from wall-clock…
- [pivotrl](pivotrl/) — PivotRL: turn-level RL from SFT trajectories for agentic post-training. PivotRL addresses the compute/generalization tension in long-horizon agentic post-training. It extracts assistant turns from expert SFT trajectories, profiles them offline under a frozen reference policy, and retains…
- [preference-optimization](preference-optimization/) — Preference Optimization: reward models, PPO-based RLHF, and direct preference methods. Post-training preference optimization: reward models, PPO-based RLHF, DPO and its variants, self-play methods, and RLAIF, with the PPO-versus-DPO evidence and length-bias caveats.
- [pretrain-index](pretrain-index/) — Pretrain-index mirror. A curated mirror of 284 technique entries from Sudhendra/pretrain-index, organized by pillar with per-pillar provenance and exclusion records.
- [pretraining-checkpoint-merging](pretraining-checkpoint-merging/) — Checkpoint merging during LLM pretraining: decay-free schedules, soups, and iterate averaging. This note is about merging checkpoints saved along a pretraining trajectory or during the stable phase of a single run.
- [pretraining-data-mixing](pretraining-data-mixing/) — Pretraining Data Mixing. Limited to selecting pretraining-domain mixtures: DoReMi, Data Mixing Laws, RegMix, and SlimPajama-DC. Cleaning, deduplication, PII, toxicity, licensing, and contamination are covered in pretraining-data-sanitization.
- [pretraining-data-sanitization](pretraining-data-sanitization/) — Pretraining Data Sanitization. Covers FineWeb, decontamination, PII, toxicity, licensing, and contamination; domain-mixture optimization lives separately in pretraining-data-mixing.
- [pruning-sparsity](pruning-sparsity/) — Pruning and Sparsity: from magnitude pruning to SparseGPT, Wanda, structured pruning, and 2:4 hardware sparsity. Weight pruning and sparsity for language models: SparseGPT, Wanda, structured pruning, Minitron-style distillation recovery, sparse-to-sparse training, and 2:4 hardware sparsity.
- [quantization](quantization/) — Quantization and precision for serving. A serving evaluation should record all three independently. FP8 can reduce stored weight bytes, but memory savings and throughput gains are separate measurements.
- [refusal-mechanisms](refusal-mechanisms/) — Refusal Mechanisms and Limits. Surveys refusal behavior and its limits, labelling claims by evidence strength and distinguishing full-text verified findings from follow-up literature.
- [refusal-removal-methods](refusal-removal-methods/) — Refusal-Removal Methods — Steering, Ablation, Orthogonalization, Tools, and Defenses. Refusal-removal techniques organized by runtime/reversible versus weight-level/permanent edits, covering steering, ablation, orthogonalization, tools, and defenses.
- [residual-foundations](residual-foundations/) — Residual-stream foundations. This note separates ideas that are often compressed into the phrase “residual networks.” A residual connection is an architectural update rule; a residual stream is the activation state carried between computations.
- [residual-stream-expansion](residual-stream-expansion/) — Residual stream expansion in practice: mHC, Block AttnRes, Gated Residuals, and embedding skip connections. A common-setup comparison of mHC-lite, Block AttnRes, and Gated Residuals from 300M to 6B parameters, with measured training and inference overhead, learning-rate sensitivity, and Embedding Skip Connections (ESC).
- [rl-task-generation](rl-task-generation/) — RL Task Generation. Verifiable-reward RL and synthetic task generation, with non-verifiable Self-Instruct and Self-Rewarding methods separated out.
- [rlvr-grpo](rlvr-grpo/) — RLVR and GRPO-style reasoning RL: verifiable rewards, policy-gradient variants, and test-time compute. RL with verifiable rewards and GRPO-style reasoning RL: policy-gradient variants, process reward models and verifiers, test-time compute, and the sharpening-versus-expansion debate.
- [rope-and-context-extension](rope-and-context-extension/) — RoPE and Context Extension. Original coverage of rotary position embeddings and the methods that extend a RoPE model's context window: position interpolation, frequency scaling, base-frequency increase, searched per-dimension rescaling, and staged extension, with reported evidence and implementation pitfalls.
- [rwkv](rwkv/) — RWKV: time mixing, recurrent state, kernels, and evaluation. RWKV is a family of recurrent token mixers, not one interchangeable equation. RWKV-4 maintains normalized channel-wise numerator and denominator statistics.
- [sadl](sadl/) — SADL — Supply And Demand Loss for JEPA representation collapse. Supply And Demand Loss for JEPA representation collapse: equations and selected algebraic properties are distinguished from author-reported experimental results.
- [scaling-laws](scaling-laws/) — Scaling Laws for Language Models: compute-optimal allocation, data limits, and where power laws break. Scaling laws for language models: Chinchilla compute-optimal scaling, data-constrained and overtraining regimes, inference-optimal allocation, MoE and hyperparameter scaling, and broken scaling laws.
- [sequence-length-curriculum](sequence-length-curriculum/) — Sequence Length Curriculum. Original coverage of staged growth of the training sequence length: reported stage budgets, design knobs, and pitfalls for keeping short-context quality.
- [serving-economics](serving-economics/) — Serving economics — cost, goodput, pricing, and offload. Serving cost, goodput, pricing, and offload: how API prices, token accounting, and hardware utilization translate into per-request economics.
- [sparks-weight-space-programming](sparks-weight-space-programming/) — Sparks of Weight-Space Programming. The experiments cover reading a network’s task or language, editing a failing network, writing networks from scratch, constructing a 1.5M-weight Go network, detecting sycophancy, and improving mathematical reasoning.
- [sparse-attention](sparse-attention/) — Sparse attention families. Compares sparse-attention designs by what support each query reads, how that support is chosen, and what state remains in the cache — NSA, DSA, CSA/CSA2, MSA/MSA2, HySparse, HISA, MInference, and more.
- [speculative-decoding](speculative-decoding/) — Speculative decoding and inference acceleration: draft, verify, and native multi-token decoding. Draft-verify speculative decoding: draft models, self-speculative and n-gram methods, Medusa, EAGLE, tree attention, lookahead, and native speculative architectures, with acceptance-rate and speedup analysis.
- [state-space-models](state-space-models/) — State Space Models: from HiPPO through Mamba-3 and the SSM–attention hybrids. An original synthesis of the canonical SSM line from HiPPO and S4 through Mamba-3 and the SSM-attention hybrids, framed around the fixed-state memory trade and its copying-task counterevidence.
- [swa-foundations](swa-foundations/) — Sliding-window attention: foundations. Sliding-window attention (SWA) restricts each query to a structured set of nearby keys. The restriction can be causal, noncausal, symmetric, dilated, or aligned to the bottom-right of a rectangular query/key matrix.
- [swa-systems](swa-systems/) — Sliding-window attention: systems and evaluation. Systems and evaluation for sliding-window attention: fused kernels, backend constraints, cache behavior, and the four mechanisms behind a typical serving claim.
- [synthetic-persona-pretraining](synthetic-persona-pretraining/) — Synthetic Persona Pretraining (SPP): alignment from token zero. SPP treats a persona as a persistent pattern in the data-generating process rather than something created only during post-training.
- [test-time-self-distillation](test-time-self-distillation/) — Test-Time Self-Distillation with Counterfactual Contexts. Beam search as test-time self-distillation via counterfactual contexts: training-free reasoning at inference, with arXiv provenance and verification limits.
- [titans-miras-memory](titans-miras-memory/) — Titans and MIRAS: test-time memorization and online optimization. Titans introduces a neural long-term memory module that learns to memorize historical context and helps attention attend to the current context while utilizing long-past information.
- [vision-foundations](vision-foundations/) — Vision foundations. Connects image representation, architecture choice, and training objective — what a model receives, what target it learns from, and how outputs are evaluated downstream.
- [weight-averaging-mechanisms](weight-averaging-mechanisms/) — Why weight averaging works—and when it fails. Why checkpoint averaging helps and when it silently hurts: variance reduction, high-curvature oscillation suppression, rank-1 trajectory geometry, reconstruction limits, and failure modes.
- [weight-space-linear-programming](weight-space-linear-programming/) — Weight-Space Linear Programming. The project starts from a rank-one edit `ΔW = u vᵀ` in a language model’s MLP `down_proj` matrices.
- [weightspacebench](weightspacebench/) — WeightSpaceBench: benchmark design and validation gaps. WeightSpaceBench v0.2 defines three suites—WSB-LM, WSB-Backdoor, and WSB-Vision—with 15 tracks and 128 unique tasks.
- [wsd-schedule](wsd-schedule/) — Warmup-Stable-Decay (WSD) Learning-Rate Schedule. Original coverage of the Warmup-Stable-Decay learning-rate schedule: the formula, reported evidence, decay-phase design, branching and reuse, and pitfalls.
- [yoco](yoco/) — YOCO and cross-layer KV-cache sharing. YOCO (You Only Cache Once) and cross-layer KV-cache sharing: decoder-decoder architectures that split a Transformer and cache cross-layer state once.

## Pretrain-index pillars

The `pretrain-index/` mirror holds curated technique entries grouped by pillar. Counts below are included entries; exclusions and rights notes are recorded in each pillar's `PROVENANCE.md` and in the pillar `README.md`.

| Pillar | Included | Excluded |
|---|---:|---:|
| [Architecture and attention](pretrain-index/architecture/) | 54 | 37 |
| [Data, tokenization, and data mixing](pretrain-index/data/) | 31 | 2 |
| [Evaluation and diagnostics](pretrain-index/evaluation/) | 9 | 0 |
| [Multimodal techniques](pretrain-index/multimodal/) | 80 | 3 |
| [Objectives and optimizers](pretrain-index/optimization/) | 43 | 12 |
| [Low-precision training](pretrain-index/precision/) | 14 | 3 |
| [Scaling laws and model growth](pretrain-index/scaling/) | 21 | 5 |
| [Systems and distributed training](pretrain-index/systems/) | 32 | 8 |
| **Total** | **284** | **70** |

## Navigating the archive

- **By topic:** use the tree or the alphabetical list above; every folder README opens with scope and boundaries and cross-links sibling topics.
- **By keyword:** see the search recipes in [SKILL.md](SKILL.md).
- **Rights and provenance:** every topic has a `PROVENANCE.md`; files that carry third-party notices point to `NOTICE.md` or `THIRD_PARTY_NOTICES.md`.
- **Contributing:** see [SKILL.md](SKILL.md) and the root [README](README.md); all new archive content is under MITNC-1.0 and must be original or properly attributed, with no vendored weights, datasets, or third-party artifacts unless explicitly permitted.

## Related root files

- [README.md](README.md) — archive purpose, license, and contribution overview.
- [SKILL.md](SKILL.md) — agent workflow for researching and browsing the archive.
- [CONCEPTS.md](CONCEPTS.md) -- cross-topic concept graph linking theme clusters, README cross-references, multi-home concepts, and pretrain-index edges.
- [LICENSE](LICENSE) — MITNC-1.0 license text.
