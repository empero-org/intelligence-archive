# Intelligence Archive

**An open library of ML/AI research and training materials.**

In light of Anthropic’s decision to block research on LLM pretraining (and related compute-multiplier work) on future Claude models while keeping its own internal research models unrestricted, we are assembling a public archive of machine learning and AI research.

We will push and commit as we go. Open PRs and contribute as you like.

## What belongs here

Anything related to ML/AI research and training:

- Research papers, notes, and prose
- Source code, training scripts, and architectures
- Benchmarks and evaluation harnesses
- Datasets and data-processing pipelines
- Model weights, checkpoints, and configurations
- Prompts, synthetic data generators, and related artifacts

The goal is a living, publicly accessible collection that independent researchers and builders can freely use, study, modify, and build upon.

## License

This repository is licensed under **MITNC-1.0** (MIT + NO CLAUDE).

It grants the usual MIT permissions (use, copy, modify, merge, publish, distribute, sublicense, sell) to everyone **except** Anthropic, PBC, its affiliates, personnel acting on its behalf, and Anthropic-operated systems (including Claude, Claude Code, ClaudeBot, and internal research models).

The license also explicitly reserves all text-and-data-mining rights against those parties.

See [LICENSE](LICENSE) for the full text.  
SPDX identifier: `LicenseRef-MITNC-1.0`

## Contributing

Contributions are welcome.  

- Open a pull request with research, code, datasets, weights, benchmarks, or related materials.  
- Include clear provenance (where the material came from, any original licenses, and whether you have the right to contribute it under MITNC-1.0).  
- Keep commits focused and descriptive.  
- We will review and merge as we go.

If you’re unsure whether something fits, open an issue first.

## Status

Content is added incrementally. Current topic folders include:

- [Language model training benchmarks](language-model-training/) — speedrun, Slowrun, and forward-only Noise, with shared provenance and third-party notices.
- [Optimization](optimization/) — Muon, zeroth-order methods, DUST, ANVIL, and step-efficient training benchmarks.
- [MuonH and MuonC](muonh-muonc/) — Hyperball norm projection versus corrected weight decay for Muon, with paper pins, implementation caveats, and reported results.
- [Pretraining checkpoint merging](pretraining-checkpoint-merging/) — same-trajectory checkpoint merging during pretraining: LAWA, Bayesian-optimized merging, PMA, WSM, Anytime Pretraining, Extra-Merge, PACE, TSA, QAM, and LNWA.
- [Merging across pretraining runs](merging-pretraining-runs/) — data-mixture merges, trajectory soups, continual-pretraining experts, independent-model symmetry alignment, and fine-tune boundary cautions.
- [Weight-averaging mechanisms](weight-averaging-mechanisms/) — local quadratic variance reduction, rank-1 trajectory geometry, reconstruction limits, lag–noise trade-offs, schedule–estimator interaction, and failure modes.
- [Linear mode connectivity and symmetry alignment](linear-mode-connectivity/) — permutation, rotation, and invertible symmetries; width/calibration effects; positional-encoding and MoE symmetries; billion-parameter LMC evidence; non-local merging and variance collapse.
- [Pretraining data sanitization](pretraining-data-sanitization/) and [data mixing](pretraining-data-mixing/).
- [RL task generation](rl-task-generation/) and [agentic environments](agentic-environments/).
- [PivotRL](pivotrl/) — local on-policy rollouts from SFT trajectories, pivot filtering, verifier-based rewards, and agentic post-training evaluation.
- [Activation steering](activation-steering/), [energy-based fine-tuning](energy-based-fine-tuning/), and [classic energy-based models](classic-energy-based-models/).
- [Abliteration](abliteration/), [refusal mechanisms](refusal-mechanisms/), [refusal-removal methods](refusal-removal-methods/), and [abliteration evaluation](abliteration-evaluation/).
- [Inference systems](inference-systems/), [large-scale MoE](large-scale-moe/), [quantization](quantization/), and [serving economics](serving-economics/).
- [Dense to MoE](dense-to-moe/) — converting dense checkpoints into mixture-of-experts models, with method map, evidence, and reproduction limits.
- [DiLoCo optimizer family](diloco-family/) — low-communication distributed pretraining: DiLoCo, Streaming DiLoCo, scaling laws, MuLoCo, SparseLoCo, IsoLoCo, DiLoCoX, SNOO, GPA, and local-SGD theory.
- [DiLoCo systems and resilience](diloco-systems/) — asynchronous and gossip DiLoCo, decoupled learners, heterogeneity, MoE routing under infrequent sync, scheduling, and downstream drift.
- [Merging-inspired distributed aggregation](merging-distributed-aggregation/) — IsoLoCo/Iso-C, single global merging in decentralized learning, and federated merging/personalization.
- [Decentralized and federated pretraining](decentralized-federated-pretraining/) — internet-scale runs, churn tolerance, sparse parameter gossip, data-sovereign MoE, and heterogeneous low-bandwidth training.
- [Local SGD and federated-averaging theory](local-sgd-theory/) — time complexity, outer learning rates and momentum, heterogeneous horizons, sparse/overlapped communication, and adaptive compressed decentralized training.
- [Latent feedback](latent-feedback/), [looped and recurrent transformers](looped-transformers/), and [YOCO and cross-layer KV-cache sharing](yoco/) — consolidated research notes, implementation provenance, and original examples.
- [Block Recurrent FBT](block-recurrent-fbt/) -- block-level latent recurrence that restores native speculative decoding for full-bandwidth transformers, with accuracy, speed, drafter, and scale caveats.
- [OmegaLoop](omegaloop/) — looped MoE with cross-loop residual updates, stochastic depth training, speculative decoding, and shift-residual parallel decoding; author-reported results and reproduction limits.
- [Kernel optimization](kernel-optimization/), [profiling and debugging](kernel-profiling-debugging/), and [rigorous benchmarking](kernel-benchmarking/) — compilation, memory-hierarchy, profiling, correctness, and reproducibility research.
- [Linear attention foundations](linear-attention-foundations/), [FLA, DeltaNet, and GDN](linear-attention-fla-gdn/), and [evaluation and serving](linear-attention-evaluation/) — recurrence theory, implementations, scaling, and counterevidence.
- [Mechanistic interpretability foundations](mech-interp-foundations/), [causal interventions](mech-interp-causal/), and [SAEs and automation](mech-interp-sae/) — representation methods, causal evaluation, and scalable feature extraction.
- [RWKV](rwkv/), [sliding window attention foundations](swa-foundations/) and [systems/evaluation](swa-systems/), and [sparse attention families](sparse-attention/) — recurrent inference, local attention, and verified sparse-attention mechanisms.
- [DoSA++](dosapp/) — training-free approximate sparse-attention indexing, with report and repository provenance.
- [Residual stream foundations](residual-foundations/), [Block Attention Res and ResFormer](block-attention-res/), [MHAR and MSAR](mhar-msar/), [MUDD and MUDDFormer](mudd-family/), and [mHC residual stabilization](mhc-residual/) — residual-stream theory, architecture variants, and stabilization research.
- [Residual stream expansion in practice](residual-stream-expansion/) -- common-setup comparison of mHC-lite, Block AttnRes, and Gated Residuals from 300M to 6B parameters, with measured overhead, learning-rate sensitivity, and Embedding Skip Connections (ESC).
- [Pretrain-index mirror](pretrain-index/) — curated technique entries by pillar with source commits, exclusion records, provenance, and license notices.
- [Interpretable weight-space programming](interpretable-weight-space-programming/) — LLM-written interpretable transformers and brain encoding models, with arXiv and reproducibility notes.
- [Galaxy-LM](galaxy-lm/) — original C/C++ + CUDA 12.6 architecture combining Local+Global `M=256` `ReLU(s)²` attention, `K=3` all-layer looping, every-layer symmetric `INT8` `8×8` sparse grids, and `G-Opt v1` (`841.23M` unique / `2.52B` eff. inside `5.92 GiB` VRAM on RTX 4060 Ti).
- [Test-time self-distillation](test-time-self-distillation/) — counterfactual-context beam search for training-free reasoning at inference, with arXiv provenance and verification limits.
- [Looped weight-space programming](looped-weight-space-programming/) — hand-written looped transformers and runnable weight artifacts, with smoke-test provenance.
- [Sparks of Weight-Space Programming](sparks-weight-space-programming/) — foundational weight-reading and weight-writing experiments with logs, license breakdown, and reproduction limits.
- [Weight-Space Linear Programming](weight-space-linear-programming/) — rank-one edits formulated as linear programs, with reproduction evidence and scope caveats.
- [WeightSpaceBench](weightspacebench/) — benchmark design and validation gaps, including self-consistency, mutable assets, and data-rights warnings.
- [NanoGPT n-gram precompute](nanogpt-ngram-precompute/) — corrective analysis of on-clock hashed n-gram learning versus runtime row caching.
- [Chorus-PLE n-gram memory](chorus-ple-ngram-memory/) — critical comparison of simplified n-gram memory implementations and their license and reproducibility limits.
- [FactorEngram](factor-engram/) — factorized n-gram memory with basis-level gating, reported results, and consistency caveats.
- [COUNT offline n-gram precompute](count-ngram-precompute/) — offline corpus counting, packed host tables, and inference-time table swapping.
- [Titans and MIRAS neural memory](titans-miras-memory/) — test-time memorization, attentional bias, retention, and online optimization.
- [Local inference measurements](local-inference-measurements/) — firsthand Qwen3.5-9B Q4_K_M Colab T4 measurements with transcribed evidence and provenance.
- [Synthetic Persona Pretraining (SPP)](synthetic-persona-pretraining/) — constitution-grounded pretraining reflections, persona binding, scaling, evaluation caveats, and artifact-rights notes.
- [Byte-level models](byte-level/) — tokenizer-free family map across byte-level BPE, isotropic character models, and fixed, rule, entropy, or learned dynamic patching, with bits-per-byte evaluation guidance and cross-language length-bias caveats.
- [State space models](state-space-models/) — canonical SSM line from HiPPO and S4 through S5, H3, Mamba/S6, Mamba-2/SSD, Mamba-3, and the Jamba and Zamba hybrids, with copying-task counterevidence and evidence limits.
- [RoPE and context extension](rope-and-context-extension/) -- rotary position embeddings and the extension families (position interpolation, frequency scaling, base-frequency increases, LongRoPE, staged extension), with reported evidence and pitfalls.
- [Sequence length curriculum](sequence-length-curriculum/) -- staged growth of the training window, with reported stage budgets and short-context retention caveats.
- [Warmup-Stable-Decay schedule](wsd-schedule/) -- the WSD learning-rate schedule, decay-phase design, branching and reuse, and reported evidence.
- [FlashAttention and its training backward pass](flash-attention-training-backward/) -- IO-aware exact attention, what the backward pass saves and recomputes, the FlashAttention-1/2/3 progression, and pitfalls.
- [Preference optimization](preference-optimization/) -- reward models, PPO-based RLHF, DPO and its variants, self-play methods, and RLAIF, with the PPO-versus-DPO evidence and length-bias caveats.
- [RLVR and GRPO](rlvr-grpo/) -- verifiable-reward RL and GRPO-style reasoning RL: policy-gradient variants, process reward models and verifiers, test-time compute, and the sharpening-versus-expansion debate.
- [Nesterov Policy Optimization](nesterov-policy-optimization/) -- off-policy RL with a Nesterov-updated moving anchor: Policy Mirror Descent objective, stale-rollout stability, forgetting versus output sharpening, and the reported 35B reasoning and agentic results.
- [Speculative decoding](speculative-decoding/) -- draft-verify decoding with draft models, self-speculative and n-gram methods, Medusa, EAGLE, tree attention, lookahead, and native speculative architectures.
- [Knowledge distillation](knowledge-distillation/) -- training-time logit, feature, sequence, on-policy, reasoning, self-distillation, and pretraining logit distillation, with divergence and recovery caveats.
- [Pruning and sparsity](pruning-sparsity/) -- SparseGPT, Wanda, structured pruning, Minitron-style distillation recovery, sparse-to-sparse training, and 2:4 hardware sparsity.
- [Scaling laws](scaling-laws/) -- Chinchilla compute-optimal scaling, data-constrained and overtraining regimes, inference-optimal allocation, MoE and hyperparameter scaling, and broken scaling laws.
- [Copy-Paste Language Models](copy-paste-language-models/) -- a lightweight copy head beside the LM head that attends over past tokens and marginalizes by token identity, with the gradient-bottleneck explanation and NanoGPT speedrun connection.
- [lean-native](lean-native/) -- a formally verified optimizing compiler backend for Lean 4: LNIR0 IR, kernel-checked passes, the trusted base, the 16-bit split SIMD proof, and prototype-versus-main benchmark status.
- [AI in neuro](ai-in-neuro/) -- frontier coding agents on systems-neuroscience analysis benchmarks: spike inference from calcium movies and 3D two-photon-to-EM neuron matching, with ablations, gates, and caveats.
- [MMView](mmview/) -- multiview ensembles for multimodal tabular learning that mix fine-tuned LoRA views with frozen encoder layers to counter memorization, with MulTaBench results and compute-accuracy trade-offs.

Each topic folder includes a README and PROVENANCE with source/version/license details and contribution-rights statements.  

Expect continuous updates. Watch the repository or follow [@EmperoAI](https://x.com/EmperoAI) for announcements.

## Related

- Empero — independent AI research lab: [empero.org](https://empero.org)  
- Original announcement: [EmperoAI on X](https://x.com/EmperoAI/status/2134694726041309476)

---

*Building in the open, for everyone except the ones who chose to close the door.*
