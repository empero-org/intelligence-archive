# Sequence Length Curriculum

*Original synthesis for the Intelligence Archive, 2026-12-24. No upstream code, weights, datasets, or model artifacts are vendored. Every quantitative result below is reported by the cited source; this archive did not reproduce it. See [PROVENANCE.md](PROVENANCE.md) for exact pins, licenses, and verification limits.*

The `pretrain-index` edge graph cites the technique id `sequence-length-curriculum` 11 times, but the upstream entry with that id was excluded from the mirror and later re-included after local correction at [`sequence-length-curriculum.md`](../pretrain-index/data/data-mixing-curriculum/sequence-length-curriculum.md). This note is original coverage of the subject under that id: training at shorter sequence lengths first and growing the window in stages, rather than training at the final length from the start.

The case for the curriculum is mostly cost. Self-attention compute grows quadratically in sequence length, and most of a pretraining run spends its tokens on general text that does not need a 128K window. The case against it is that the model must be adapted to each new length, and the adaptation can cost short-context quality, positional-encoding stability, or both. This note collects the reported evidence, the knobs, and the failure modes. Positional-encoding details are in [RoPE and context extension](../rope-and-context-extension/README.md); the data side is in [pretraining data mixing](../pretraining-data-mixing/README.md) and the mirror entry on [mid-training and annealing](../pretrain-index/data/data-mixing-curriculum/mid-training-annealing-cooldown.md).

## 1. What the curriculum changes

A staged length schedule chooses, for each phase of training:

- the sequence length (and thus the attention FLOPs per token),
- the positional-encoding parameters for that length (base, scale, or per-dimension factors),
- the data mix (long documents, code repositories, books, or short high-quality text),
- the step or token budget before moving to the next length, and
- the gate for moving on (usually a retrieval check at the current length plus recovery of short-context performance).

The final stage is usually the expensive one, so the design question is how little long-context training is enough and what has to be held fixed to keep the short-context ability.

## 2. Reported evidence

| Source | Schedule | Reported result (author-reported) |
|---|---|---|
| Llama 3 (arXiv:2407.21783) | 405B model: context grown in six stages from 8K to 128K, about 800B training tokens; long training is deferred because self-attention compute grows quadratically | Success is judged by whether short-context evaluations recover completely and needle-in-a-haystack tasks are solved up to the new length. The annealing phase then runs 40M tokens at 128K |
| Position Interpolation (arXiv:2306.15595) | One extension stage from the original window to 32,768 tokens with at most 1,000 fine-tuning steps | Extends LLaMA 7B to 65B while preserving quality on tasks inside the original window |
| YaRN (arXiv:2309.00071) | Frequency interpolation plus temperature scaling, fine-tuned at the extended length | Reports 10x fewer tokens and 2.5x fewer training steps than prior extension methods, and extrapolation past the fine-tuning length |
| LongRoPE (arXiv:2402.13753) | Progressive extension: fine-tune to 256K, then a second positional interpolation to 2,048K; re-adjust on 8K to recover short-context performance | Reaches a 2,048K window with up to 1,000 fine-tuning steps at 256K training lengths |
| LongRoPE2 (arXiv:2502.20082) | Mixed context window training: long-window and short-window batches are trained together, with the original RoPE for short sequences | LLaMA3-8B to a 128K effective context while retaining over 98.5% of short-context performance, using 10B tokens (80x fewer than Meta's approach, as reported) |
| DeepSeek-V3 (arXiv:2412.19437) | After pretraining at 4K, YaRN is applied in two phases of 1,000 steps each: 4K to 32K, then to 128K | Reported NIAH performance across context lengths up to 128K |
| Data engineering for 128K (arXiv:2402.10171) | Continual pretraining on 1B to 5B tokens of a balanced long-document mixture | 500M to 5B tokens are reported as enough to retrieve information anywhere in a 128K context; domain balance and length upsampling matter more than upsampling books |
| ProLong (arXiv:2410.02660) | 8B model from Llama-3, 40B tokens of long-context continued training; sequence length set beyond the evaluation length | Reports that training with a sequence length beyond the evaluation length boosts long-context performance, and a model usable up to 512K tokens |
| Scaling laws of RoPE extrapolation (arXiv:2310.05209) | Base frequency chosen jointly with the tuning length | Reports extrapolation to one million tokens from a 16,384-token training length on LLaMA2 7B and 13B |

The mirror entry on [dynamic YaRN window warmup](../pretrain-index/architecture/positional-encoding/dynamic-yarn-window-warmup.md) describes a related design in which YaRN frequency interpolation and temperature scaling are applied inside the pretraining loop, synchronized with a window-size warmup, rather than as a post-hoc patch.

## 3. Design knobs

- **When to extend.** Llama 3 defers long-sequence training to the final stages because of quadratic attention compute. Extending early spends FLOPs on long windows before the model has learned general text.
- **How much per stage.** The reported budgets range from about 1,000 fine-tuning steps per stage (Position Interpolation, LongRoPE, the two DeepSeek-V3 YaRN phases) to about 800B tokens across six stages (Llama 3 405B) to 40B tokens in one long-context continued-training run (ProLong). The spread reflects different starting points and goals, not a standard recipe.
- **Whether to keep short-window batches.** LongRoPE2 trains long and short windows together with the original RoPE for short sequences; LongRoPE re-adjusts on 8K to recover short-context performance; Llama 3 treats recovery of short-context evaluations as a gate. All three address the same failure.
- **Positional parameters per stage.** Each stage needs its own base or scale choice, and the choice must match between training and serving. See [RoPE and context extension](../rope-and-context-extension/README.md).
- **Data mix for the long stage.** Code repositories and books are reported as strong long-data sources only when combined with high-quality short data; balanced domain mixtures and length upsampling beat naive book upsampling in the data-engineering study.
- **Evaluation gate.** The reported gate is retrieval at the new length plus retention of short-context benchmarks. Perplexity alone is not sufficient.

## 4. Pitfalls

- **Losing short-context ability.** Extension training on long documents alone can degrade short-context tasks. Mixed-window training, 8K re-adjustment, or explicit short-context recovery checks are the reported remedies.
- **Unmatched positional parameters.** Growing the window without updating the positional encoding (or updating it without training) gives a model whose rotations are out of distribution. The RoPE note covers the parameter choices and the train/serve mismatch.
- **Masking and packing errors.** Packed documents need per-document position resets and intra-document masking at every length; a mask that is correct at 8K can silently leak across documents at 128K. See [document packing and intra-document masking](../pretrain-index/data/data-mixing-curriculum/document-packing-intra-doc-masking.md).
- **Sequence-parallel machinery.** Long stages need context or sequence parallelism, and the global position ids must be passed correctly to each shard. See [context parallelism](../pretrain-index/systems/parallelism-communication/context-parallelism-ring-ulysses.md).
- **Optimizer and schedule state across stages.** The learning rate at the start of a long stage, and whether the schedule restarts, is a design choice; the archive's [WSD schedule](../wsd-schedule/README.md) note covers the decay-phase alternatives.
- **Nominal versus effective context.** A stage that reaches a nominal 128K window does not establish 128K effective retrieval; the evaluation gate must be retrieval at that length.
- **Scale transfer.** The Llama 3 staged result is for the 405B model; the small-model extension studies (LLaMA2 7B to 13B, LLaMA3-8B) do not show that the same stage budget is right at every scale.

## 5. What this note does not establish

- No result was independently reproduced; all numbers are author-reported at the cited versions and scales.
- The cited studies start from different base models, use different extension methods, and evaluate with different protocols, so their budgets and percentages are not directly comparable.
- The claim that training beyond the evaluation length helps (ProLong) is reported at 8B scale on one continued-training recipe; it is not established as a general rule.
- The curriculum's benefit over simply training at the final length from the start is not measured head-to-head in the sources cited here; the evidence is cost reasoning plus extension results.
- No paper text, figures, tables, code, datasets, weights, checkpoints, or artifacts are vendored.

## 6. Related archive notes

- [RoPE and context extension](../rope-and-context-extension/README.md): positional-encoding methods and pitfalls behind each stage.
- [WSD schedule](../wsd-schedule/README.md): the decay-phase schedule that usually coincides with the final long-context stage.
- [Pretraining data mixing](../pretraining-data-mixing/README.md): the data side of long-context stages.
- [Sliding-window attention foundations](../swa-foundations/README.md) and [sliding-window attention systems](../swa-systems/README.md): attention sparsity as a way to avoid quadratic cost at long windows.
- [State-space models](../state-space-models/README.md) and [linear attention foundations](../linear-attention-foundations/README.md): subquadratic alternatives.
- Mirror entries: [dynamic YaRN window warmup](../pretrain-index/architecture/positional-encoding/dynamic-yarn-window-warmup.md), [LongRoPE and LongRoPE2](../pretrain-index/architecture/positional-encoding/longrope-non-uniform-extension.md), [RoPE extrapolation scaling laws](../pretrain-index/scaling/scaling-laws/rope-and-long-context-scaling-laws.md), [mid-training and annealing](../pretrain-index/data/data-mixing-curriculum/mid-training-annealing-cooldown.md), [document packing and intra-document masking](../pretrain-index/data/data-mixing-curriculum/document-packing-intra-doc-masking.md), [in-context pretraining and semantic packing](../pretrain-index/data/data-mixing-curriculum/in-context-pretraining-semantic-packing.md), [context parallelism](../pretrain-index/systems/parallelism-communication/context-parallelism-ring-ulysses.md), [progressive resolution and FPS video curriculum](../pretrain-index/multimodal/video-world-models/progressive-resolution-fps-video-curriculum.md).

## References

- Meta AI. *The Llama 3 Herd of Models.* arXiv:2407.21783v3 (2024). License: arXiv non-exclusive distribution.
- Shouyuan Chen, Sherman Wong, Liangjian Chen, Yuandong Tian. *Extending Context Window of Large Language Models via Positional Interpolation.* arXiv:2306.15595v2 (2023). License: CC BY 4.0.
- Bowen Peng, Jeffrey Quesnelle, Honglu Fan, Enrico Shippole. *YaRN: Efficient Context Window Extension of Large Language Models.* arXiv:2309.00071v3 (2023, updated 2026). License: CC BY 4.0.
- Yiran Ding et al. *LongRoPE: Extending LLM Context Window Beyond 2 Million Tokens.* arXiv:2402.13753v1 (2024). License: CC BY-NC-ND 4.0.
- Ning Shang et al. *LongRoPE2: Near-Lossless LLM Context Window Scaling.* arXiv:2502.20082v1 (2025). License: CC BY-NC-ND 4.0.
- DeepSeek-AI. *DeepSeek-V3 Technical Report.* arXiv:2412.19437v2 (2024, updated 2025). License: arXiv non-exclusive distribution.
- Yao Fu, Rameswar Panda, Xinyao Niu, Xiang Yue, Hannaneh Hajishirzi, Yoon Kim, Hao Peng. *Data Engineering for Scaling Language Models to 128K Context.* arXiv:2402.10171v1 (2024). License: CC BY 4.0.
- Tianyu Gao, Alexander Wettig, Howard Yen, Danqi Chen. *How to Train Long-Context Language Models (Effectively).* arXiv:2410.02660v4 (2024, updated 2025). License: arXiv non-exclusive distribution.
- Xiaoran Liu, Hang Yan, Shuo Zhang, Chenxin An, Xipeng Qiu, Dahua Lin. *Scaling Laws of RoPE-based Extrapolation.* arXiv:2310.05209v2 (2023, updated 2024). License: arXiv non-exclusive distribution.
