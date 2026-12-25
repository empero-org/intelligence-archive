# RoPE and Context Extension

*Original synthesis for the Intelligence Archive, 2026-12-24. No upstream code, weights, datasets, or model artifacts are vendored. Every quantitative result below is reported by the cited source; this archive did not reproduce it. See [PROVENANCE.md](PROVENANCE.md) for exact pins, licenses, and verification limits.*

The `pretrain-index` edge graph cites the technique id `rope-and-context-extension` more often than any other entry. The upstream entry with that id was excluded from the mirror for a confirmed technical fault recorded in [the architecture pillar provenance](../pretrain-index/architecture/PROVENANCE.md), and was later re-included after local correction at [`rope-and-context-extension.md`](../pretrain-index/architecture/positional-encoding/rope-and-context-extension.md). This note is original coverage of the subject under that id: rotary position embeddings (RoPE) and the methods that extend a RoPE model's usable context window.

It covers the mechanism, why a RoPE model stops generalizing at its training length, the extension families (position interpolation, frequency scaling, base-frequency increase, searched per-dimension rescaling, and staged extension), the reported evidence for each, and the implementation pitfalls that decide whether a change helps. Related mirror entries are linked throughout rather than repeated: [LongRoPE and LongRoPE2](../pretrain-index/architecture/positional-encoding/longrope-non-uniform-extension.md), [dynamic YaRN window warmup](../pretrain-index/architecture/positional-encoding/dynamic-yarn-window-warmup.md), [NoPE and hybrid iRoPE](../pretrain-index/architecture/positional-encoding/nope-and-hybrid-irope.md), [multimodal RoPE](../pretrain-index/architecture/positional-encoding/multimodal-rope-mrope.md), and [RoPE extrapolation scaling laws](../pretrain-index/scaling/scaling-laws/rope-and-long-context-scaling-laws.md). Staged length training is covered separately in [sequence length curriculum](../sequence-length-curriculum/README.md).

## 1. RoPE in brief

RoPE (Su et al., 2021) rotates each query and key vector in two-dimensional pairs by an angle proportional to the token position:

```text
(R^d_{Theta,n})_i = [[cos(n * theta_i), -sin(n * theta_i)],
                     [sin(n * theta_i),  cos(n * theta_i)]]
theta_i = base^(-2i / d),  i = 0 .. d/2 - 1
```

Because the same rotation is applied to queries and keys, the attention score between positions `m` and `n` depends only on `m - n`. The paper reports that this gives relative position dependence inside the attention product, decaying inter-token dependence with distance, and sequence-length flexibility, and it evaluates the result on long-text classification. The default base in the original formulation is 10,000; the Code Llama report confirms that 10,000 is the default it raises to 1,000,000 for long-context fine-tuning.

Each pair `i` rotates at a wavelength of `2 * pi * base^(2i / d)` tokens. High-frequency pairs (small `i`, short wavelength) encode local order; low-frequency pairs (large `i`, wavelength of thousands to millions of tokens) encode coarse distance. Almost every extension method is a choice about how to treat the low-frequency pairs when the model is asked to run past the length it was trained on.

## 2. Why a RoPE model stops at its training length

Three observations recur across the literature:

- **Unseen rotation arcs.** During pretraining at length `L`, a pair whose wavelength is much longer than `L` never completes a full rotation. The model only sees a narrow arc near angle zero and extrapolates badly to larger angles. Liu et al. (2023) call this the critical dimension for extrapolation and tie the safe base value to the tuning length; their framework predicts when extrapolation holds and reports extrapolation to one million tokens from a 16,384-token training length on LLaMA2 7B and 13B.
- **Attention logit growth.** Extrapolated scores can grow with distance and push softmax into saturation. Position Interpolation (Chen et al., 2023) derives an upper bound on attention scores that is at least about 600 times smaller for interpolation than for extrapolation, which is the paper's stability argument.
- **Data and task evidence.** Perplexity on ordinary text barely moves when long-range retrieval fails, because most tokens depend on nearby context. The long-context training literature therefore evaluates with retrieval and downstream tasks rather than average loss alone (see, for example, the ProLong study and the data-engineering study cited below).

## 3. Extension families

| Family | What changes | Primary pin | Reported result (author-reported) |
|---|---|---|---|
| Position Interpolation (PI) | Input positions are linearly down-scaled by `L_orig / L_target`, so a longer window reuses the trained angle range | Chen et al., 2023, arXiv:2306.15595 | Extends LLaMA 7B to 65B to 32,768 tokens with at most 1,000 fine-tuning steps, keeping the architecture |
| NTK-aware scaling | The base is raised as a function of the scale factor so low-frequency pairs rotate faster, with no fine-tuning | Community method (bloc97, LocalLLaMA, 2023); noted as concurrent in the Code Llama report | Cited qualitatively in later papers; no peer-reviewed pin in this note |
| NTK-by-parts / YaRN | Per-dimension ramp between interpolation and extrapolation based on wavelength, plus attention temperature scaling | Peng et al., 2023, arXiv:2309.00071 | Extends LLaMA context with 10x fewer tokens and 2.5x fewer training steps than prior methods, and extrapolates past the fine-tuning length |
| Base-frequency increase | A single larger base (`theta`) for all pairs | Code Llama (Roziere et al., 2023, arXiv:2308.12950); Llama 3 (2024, arXiv:2407.21783) | Code Llama: base 10,000 to 1,000,000, long-context fine-tuning at 16,384 tokens, stable behavior reported up to 100,000 tokens. Llama 3: base 500,000 in all three sizes |
| Searched per-dimension rescaling | A vector of per-pair factors found by search under monotonicity constraints | LongRoPE (Ding et al., 2024, arXiv:2402.13753); LongRoPE2 (Shang et al., 2025, arXiv:2502.20082) | LongRoPE: 2,048K context with up to 1,000 fine-tuning steps at 256K training length, short-context performance recovered by re-adjusting on 8K. LongRoPE2: LLaMA3-8B to a 128K effective context while retaining over 98.5% of short-context performance with 10B tokens, 80x fewer than Meta's approach as reported |
| Staged / progressive extension | The window is grown in steps, each with its own training or rescaling | Llama 3 (405B): six stages from 8K to 128K, about 800B tokens. LongRoPE: 256K then 2,048K. DeepSeek-V3: YaRN applied in two 1,000-step phases, 4K to 32K then to 128K | See [sequence length curriculum](../sequence-length-curriculum/README.md) for the training side |

Two details from the DeepSeek-V3 report (arXiv:2412.19437) are worth recording because they are rarely stated in summaries. The YaRN configuration is applied only to the decoupled shared key, with scale `s = 40`, `alpha = 1`, `beta = 32`, and temperature term `sqrt(t) = 0.1 ln(s) + 1`. The hyperparameters are the same in both extension phases.

The data side of context extension is a separate lever. The data-engineering study (arXiv:2402.10171) reports that 500 million to 5 billion tokens of a balanced long-document mixture are enough for continual pretraining to 128K, and that naively upsampling long books is worse than balancing domains and upsampling length within them. The ProLong study (arXiv:2410.02660) reports that training at a sequence length beyond the evaluation length boosts long-context performance, and that code repositories and books are strong long-data sources only when mixed with high-quality short data.

## 4. Implementation pitfalls

- **FP32 rotation arithmetic.** Compute the cos/sin tables in FP32 and apply the rotation in FP32 before casting back to the model dtype. Casting the cos/sin values to a BF16 input dtype first rounds the angle at every position, and the error grows with position, which is exactly the fault recorded for the mirror entry on this subject before its local correction.
- **Train/serve config mismatch.** A checkpoint's base, scale factor, per-dimension factors, and temperature term must match between training and serving. Serving a rescaled checkpoint with default settings, or changing `rope_scaling` in the config without retraining, degrades output silently rather than raising an error.
- **Cached keys after a scaling switch.** If a method switches between a short-context and a long-context factor (LongRoPE's dual factors) or changes the base, keys already in the KV cache were rotated with the old parameters. Re-rotate the cache or keep one parameter set per request; the mid-decode switch is the failure mode noted in [LongRoPE](../pretrain-index/architecture/positional-encoding/longrope-non-uniform-extension.md).
- **Temperature scaling counted twice.** When a method folds its attention temperature into cos and sin, both queries and keys are scaled, so the logits see the square of the factor. Implementations that instead apply the temperature to the attention weights are not interchangeable with the folded version.
- **Position ids in packed sequences.** Packed documents need position ids reset at each document boundary; otherwise the rotation angles are those of a single long document and the model sees positions it was not trained on. See [document packing and intra-document masking](../pretrain-index/data/data-mixing-curriculum/document-packing-intra-doc-masking.md).
- **Sharded sequence positions.** Context-parallel and sequence-parallel implementations must pass global positions to each shard. See [context parallelism](../pretrain-index/systems/parallelism-communication/context-parallelism-ring-ulysses.md).
- **Logit scale interactions.** Frequency scaling and temperature terms change the attention logit distribution. If a model already uses logit softcapping or quiet-softmax sinks, re-check the interaction; see [scalable softmax and temperature scaling](../pretrain-index/architecture/attention-mechanisms/scalable-softmax-and-temp-scaling.md) and [attention sinks](../pretrain-index/architecture/attention-mechanisms/attention-sinks-and-quiet-softmax.md).
- **Effective versus nominal context.** A 128K nominal window does not imply 128K effective retrieval. Evaluate with retrieval tasks at the target length, not with perplexity alone.

## 5. What this note does not establish

- No result in the cited papers was independently reproduced here; all numbers are author-reported at the stated scales and versions.
- Most extension results come from fine-tuning LLaMA2, LLaMA3, Mistral, or Phi3 models of 7B to 65B parameters on retrieval-style benchmarks. They do not establish that the same method is optimal for a model pretrained from scratch at the target length.
- The critical-dimension analysis predicts when extrapolation breaks; it does not by itself pick a base for a new model, because the choice interacts with the training length distribution and the data mix.
- NTK-aware scaling is a community method without a peer-reviewed pin; its behavior is described only as reported in the papers that cite it.
- The LongRoPE and LongRoPE2 reports use a different evaluation set and protocol from the position-interpolation and YaRN reports, so their percentages should not be compared directly.

## 6. Related archive notes

- [Sequence length curriculum](../sequence-length-curriculum/README.md): staged growth of the training window and its evidence.
- [Sliding-window attention foundations](../swa-foundations/README.md) and [sliding-window attention systems](../swa-systems/README.md): attention sparsity as an alternative to extending the window.
- [State-space models](../state-space-models/README.md) and [linear attention foundations](../linear-attention-foundations/README.md): subquadratic alternatives that carry their own position handling.
- [Pretraining checkpoint merging](../pretraining-checkpoint-merging/README.md): how extension stages interact with checkpoint reuse and averaging.
- Mirror entries: [RoPE extrapolation scaling laws](../pretrain-index/scaling/scaling-laws/rope-and-long-context-scaling-laws.md), [LongRoPE and LongRoPE2](../pretrain-index/architecture/positional-encoding/longrope-non-uniform-extension.md), [dynamic YaRN window warmup](../pretrain-index/architecture/positional-encoding/dynamic-yarn-window-warmup.md), [NoPE and hybrid iRoPE](../pretrain-index/architecture/positional-encoding/nope-and-hybrid-irope.md), [multimodal RoPE](../pretrain-index/architecture/positional-encoding/multimodal-rope-mrope.md), [T5 relative position bias](../pretrain-index/architecture/positional-encoding/t5-relative-position-bias.md), [path attention Householder position encoding](../pretrain-index/architecture/positional-encoding/path-attention-householder-pe.md).

## References

- Jianlin Su, Yu Lu, Shengfeng Pan, Ahmed Murtadha, Bo Wen, Yunfeng Liu. *RoFormer: Enhanced Transformer with Rotary Position Embedding.* arXiv:2104.09864v5 (2021, updated 2023). License: CC BY-NC-ND 4.0.
- Shouyuan Chen, Sherman Wong, Liangjian Chen, Yuandong Tian. *Extending Context Window of Large Language Models via Positional Interpolation.* arXiv:2306.15595v2 (2023). License: CC BY 4.0.
- Bowen Peng, Jeffrey Quesnelle, Honglu Fan, Enrico Shippole. *YaRN: Efficient Context Window Extension of Large Language Models.* arXiv:2309.00071v3 (2023, updated 2026). License: CC BY 4.0.
- Baptiste Roziere et al. *Code Llama: Open Foundation Models for Code.* arXiv:2308.12950v3 (2023, updated 2024). License: CC BY 4.0.
- Yiran Ding et al. *LongRoPE: Extending LLM Context Window Beyond 2 Million Tokens.* arXiv:2402.13753v1 (2024). License: CC BY-NC-ND 4.0.
- Ning Shang et al. *LongRoPE2: Near-Lossless LLM Context Window Scaling.* arXiv:2502.20082v1 (2025). License: CC BY-NC-ND 4.0.
- Xiaoran Liu, Hang Yan, Shuo Zhang, Chenxin An, Xipeng Qiu, Dahua Lin. *Scaling Laws of RoPE-based Extrapolation.* arXiv:2310.05209v2 (2023, updated 2024). License: arXiv non-exclusive distribution.
- Meta AI. *The Llama 3 Herd of Models.* arXiv:2407.21783v3 (2024). License: arXiv non-exclusive distribution.
- DeepSeek-AI. *DeepSeek-V3 Technical Report.* arXiv:2412.19437v2 (2024, updated 2025). License: arXiv non-exclusive distribution.
- Yao Fu, Rameswar Panda, Xinyao Niu, Xiang Yue, Hannaneh Hajishirzi, Yoon Kim, Hao Peng. *Data Engineering for Scaling Language Models to 128K Context.* arXiv:2402.10171v1 (2024). License: CC BY 4.0.
- Tianyu Gao, Alexander Wettig, Howard Yen, Danqi Chen. *How to Train Long-Context Language Models (Effectively).* arXiv:2410.02660v4 (2024, updated 2025). License: arXiv non-exclusive distribution.
