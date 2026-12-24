# Residual stream expansion in practice: mHC, Block AttnRes, Gated Residuals, and embedding skip connections

*Original synthesis for the Intelligence Archive, 2026-12-24. No upstream code, weights, datasets, or model artifacts are vendored. Every quantitative result below is a report from the cited paper at its pinned arXiv version, not an independent reproduction. See [PROVENANCE.md](PROVENANCE.md) for the source pin, license, and verification limits.*

Residual-stream expansion methods change the path that carries the residual stream through a Transformer. Hyper-Connections and mHC widen the stream into several parallel streams and learn how each layer reads, writes, and mixes them. Attention Residuals and Block AttnRes keep a single stream but let each layer read a learned softmax combination of earlier layer outputs or block summaries. Gated Residuals keep several streams and replace the mixing matrix with input-dependent elementwise read gates and scalar write gates. The archive covers these families individually in [mHC and residual-stream stabilization](../mhc-residual/README.md), [Block Attention Residuals and ResFormer](../block-attention-res/README.md), [MHAR and MSAR](../mhar-msar/README.md), [MUDD and MUDDFormer](../mudd-family/README.md), and [residual-stream foundations](../residual-foundations/README.md).

This note covers the common-ground comparison in *Residual Stream Expansion in Practice: Costs, Trade-offs, and Embedding Skip Connections* (Abreu et al., arXiv:2612.36000v1, 21 December 2026, CC BY 4.0). The paper trains mHC, Block AttnRes, and Gated Residuals under one recipe from 300M to 6B parameters, measures the training and inference overhead of optimized implementations, tests learning-rate sensitivity and seed variance, and evaluates Embedding Skip Connections (ESC), a per-layer shortcut from the normalized token embedding that is nearly free and recovers part of the gain of residual-stream expansion. This note is a summary and boundary map, not a re-derivation of any single method; use the linked topic notes for the original mechanisms and their provenance.

## 1. Scope and name resolution

| Name in the paper | What it means here | Archive home and boundary |
|---|---|---|
| mHC | The paper uses the **mHC-lite** parameterization (Yang and Gao, 2026) with `n = 4` streams: the mixing matrix is an exact convex combination of permutation matrices (doubly stochastic) instead of an approximate Sinkhorn-Knopp projection. | [mHC and residual-stream stabilization](../mhc-residual/README.md) covers the original mHC, Hyper-Connections, and mHC-lite's relation to them. Results here are for mHC-lite, not the Sinkhorn-constrained mHC. |
| Block AttnRes | The blockwise Attention Residuals variant (Kimi Team, 2026), with `N ≈ 8` blocks in the main comparison and `N ≈ 4` in the ESC comparison. | [Block Attention Residuals and ResFormer](../block-attention-res/README.md) covers AttnRes, Block AttnRes, name collisions (BAR, BARFI-Q), and the value-residual ResFormer line. |
| Gated Residuals (GR) | The Qwen Team (2026) multi-stream residual with input-dependent elementwise read gates (rank-`r` bottleneck, `r = d/8`) and scalar write gates, and no stream-mixing matrix. | No dedicated archive topic existed before this note; the method is related to the multi-stream family in [mHC and residual-stream stabilization](../mhc-residual/README.md) and the residual-routing discussion in [residual-stream foundations](../residual-foundations/README.md). |
| ESC | **Embedding Skip Connections** in this paper: the normalized token embedding is added to the residual stream before every layer after layer 0 through one learned scalar per layer (per stream when the residual is multi-stream). | Not the value-head reuse in [YOCO](../yoco/README.md)'s SkipV1Former and not the multi-head residual in [MHAR and MSAR](../mhar-msar/README.md). See Section 8. |

The paper is dense-only: it does not test mixture-of-experts models, pipeline parallelism, or frontier-scale training. Its largest model is 6B parameters at 20 tokens per parameter (TPP); its longest horizon is 500 TPP at 500M parameters. The main comparison covers mHC, Block AttnRes, and Gated Residuals; Full AttnRes, DenseFormer (except one 100 TPP check), and other extensions are not part of the main sweep.

## 2. Mechanisms and added state

The paper's Table 1 gives the added parameters, retained residual-state storage, and added FLOPs relative to the baseline transformer (`L` layers, each with attention and FFN sublayers; `T` tokens; `d` hidden width; `K` Sinkhorn iterations; `r` GR bottleneck rank; `N` AttnRes blocks; `n` streams):

| Method | Extra parameters | Retained residual state | Extra FLOPs | Knobs |
|---|---|---|---|---|
| Baseline | none | `O(T d)` | none | none |
| Block AttnRes | `O(L d)` | `O(N T d)` | `O(L N T d)` | `N` |
| mHC (Sinkhorn) | `O(L n^3 d)` | `O(n T d)` | `O(L T (n^3 d + K n^2))` | `n`, `K` |
| mHC-lite (permutations) | `O(L n d (n + n!))` | `O(n T d)` | `O(L T n d (n + n!))` | `n` |
| Gated Residual | `O(L n d (r + n))` | `O(n T d)` | `O(L T n d (r + n))` | `n`, `r` |
| Embedding skip connection | `O(L + d)` | `O(T d)` | `O(L T d)` | none |

Notes on the mechanisms, as summarized in the paper (see the linked topic notes for derivations and original sources):

- **mHC-lite** widens the residual stream to `n` parallel streams. Each sublayer predicts per-token read, write, and mixing coefficients from the normalized streams; the mixing matrix is a convex combination of permutation matrices, which is exactly doubly stochastic, so stream mixing only redistributes signal across streams and the sum over streams is preserved through depth. The read and write coefficients are non-negative. With `n = 4`, `n! = 24` permutation matrices are combined.
- **Block AttnRes** keeps one stream but partitions the `2L` sublayers into `N` contiguous blocks. Each block stores a summary of its sublayer outputs; each sublayer attends with a learned pseudo-query over the embedding, completed block summaries, and the current partial block sum. This makes depth routing input-dependent and stores `N` block representations instead of `n` streams.
- **Gated Residuals** keep `n` streams with no mixing matrix. Each sublayer reads an elementwise-gated average of the normalized streams and writes its output back to every stream through a scalar gate:
  `x_tilde = (1/n) * sum_i g_i * RMSNorm_i(h_i)`, `h_i <- h_i + w_i * F(x_tilde)`, with read gates `g_i` in `(0,1)^d` produced by a rank-`r` bottleneck and write gates `w_i` in `(0,2)` produced by a linear projection. Because streams never mix, each stream keeps an identity path and accumulates the same sublayer outputs with its own write gates.
- **Embedding skip connection (ESC)** adds the normalized embedding `e = RMSNorm_E(u)` to the stream before every layer after layer 0 with a learned scalar `alpha_l`, initialized to 1. It adds `L` scalars and one shared embedding normalization for the single-stream baseline, and per-stream scalars for multi-stream methods.

## 3. Comparison setup

- **Models:** dense decoder-only Transformers, pre-norm with RMSNorm, SwiGLU FFN, Llama-3 tiktoken tokenizer with a vocabulary of 128,256 tokens, untied input and output embeddings, maximum sequence length 8192. Weights are truncated-normal with `sigma = d^{-1/2}` (`h^{-1/2}` for the FFN down-projection), scaled by `1/sqrt(2(l+1))` at layer `l`.
- **Scales:** 300M, 500M, 1B, 3B, and 6B parameters at 20 TPP; 300M to 3B at 100 TPP; 500M data-scaling runs at 100, 200, 300, and 500 TPP. All model-scaling runs sweep the peak learning rate per method at each size; data-scaling runs use a fixed peak learning rate of `3e-3` and are used for trends across horizons rather than for method comparison.
- **Optimization:** AdamW (`beta1 = 0.9`, `beta2 = 0.95`, `eps = 1e-8`), gradient-norm clipping at 1.0, linear warmup over the first 10% of steps, cosine decay to `3e-10`, and weight decay `1/(tau * N_steps)` with `tau = 0.0732`.
- **Hardware and parallelism:** NVIDIA GB300 GPUs, fully sharded data parallelism, no pipeline parallelism, no activation checkpointing in the overhead measurements. Global batch size is the optimal batch size for the token budget, realized with data parallelism and gradient accumulation; other methods train for slightly more steps because their parameter counts are higher (about 1% more for mHC `n=4` and 10-17% more for GR `n=4` at 20 TPP).
- **Implementations:** each method uses the fastest implementation the authors found, following the original authors' recommendations where applicable; the paper also reports plain PyTorch reference overheads at 6B (Section 6).

## 4. Loss gains at matched compute

At 20 TPP, all three methods improve over the baseline at every model size up to 6B. The paper measures compute efficiency as the fraction of training compute saved at the baseline's final validation loss, interpolating validation loss linearly in log training FLOPs between adjacent model sizes:

| Method (20 TPP) | Compute saved at matched loss | Notes |
|---|---|---|
| mHC (n = 4) | 18-20% at every scale (18.9% at 6B) | Most consistent across scale. |
| Block AttnRes (N ≈ 8) | 7.7% at 500M to 14.4% at 6B | Tends to improve with size, but the trend is not monotonic. |
| Gated Residual (n = 4) | 17% at 500M and 1B; 5-8% at 3B and 6B | Savings drop at larger scale; its overhead includes extra controller FLOPs, while mHC and Block AttnRes overhead is mostly memory traffic. |

At 100 TPP, the reported compute savings are 17% (mHC), 12% (Gated Residual), and 7% (Block AttnRes) at 500M, and 27%, 25%, and 19% at 1B. Extending the 500M model from 100 to 500 TPP leaves each method's gain over the baseline largely unchanged (fixed learning rate, so this is a trend check).

The paper also reports held-out bits per byte (BPB) on DCLM data in its Appendix F, in addition to validation loss. It does not report downstream benchmark scores such as MMLU.

## 5. Learning-rate sensitivity and seed variance

Learning-rate tuning is not a minor detail in this comparison:

- At 20 TPP, the best peak learning rate for mHC, Block AttnRes, and Gated Residual tends to be 2-3 times lower than the baseline's.
- Trained at the baseline's optimal learning rate, mHC and Block AttnRes lose much of their performance gain; Gated Residual is less sensitive and keeps about half of its improvement.
- At 3B, mHC performs worse than the baseline at the baseline's optimal learning rate (2.255 vs 2.200). At 6B, mHC performs worse even at one-third of the baseline's optimal learning rate (2.097 vs 2.053). Moving one sweep step above the optimal learning rate increases final loss by 0.06-0.08 for mHC, versus about 0.02 for the other methods.
- At 100 TPP, the shift largely disappears: the methods' optima are similar to the baseline's, and each method improves on the baseline when trained at the baseline's learning rate. At 100 TPP a few optima remain at the edge of the sweep, and ESC variants use smaller sweeps, so their optimum is not always bracketed (Table 4).

Seed variance was measured at 500M parameters and 100 TPP with three seeds per method, varying initialization and data order. Final loss varies across seeds by 0.007-0.015 for every method (baseline 0.008), but this variation is partly shared. Each method's gap to the baseline at the same seed varies by at most 0.01: mHC -0.031 to -0.038, Gated Residual -0.054 to -0.056, Block AttnRes -0.012 to -0.022. Every method improves on the baseline at every seed. All other runs in the paper use a single seed shared across methods.

## 6. Training overhead, memory, and wall-clock savings

Training overhead is measured at 6B, 11B, and 30B parameters, relative to a baseline measured in the same job. At 6B and 11B, the overheads use 128 GB300 GPUs with 8192 tokens per GPU; GR `n=4` runs out of memory at 30B with 8192 tokens per GPU, so its 30B overhead is estimated from a 4096-token-per-GPU run.

Fastest implementation, from the paper's Table 10 (percent change relative to baseline):

| Method (fastest implementation) | 6B step time | 6B peak memory | 30B step time | 30B peak memory |
|---|---:|---:|---:|---:|
| mHC (n = 4) | +18.4 | +42.7 | +14.6 | +38.4 |
| Block AttnRes (N ≈ 8) | +7.4 | +12.0 | +4.5 | +9.4 |
| Gated Residual (n = 4) | +21.9 | +92.1 | +19.2* | +88.9* |
| ESC | +0.7 | +0.4 | +0.4 | +0.2 |
| mHC (n = 2) + ESC | +11.4 | +25.7 | +6.6 | +23.1 |
| Gated Residual (n = 2) + ESC | +14.3 | +47.5 | +11.4 | +44.0 |
| Block AttnRes (N ≈ 4) + ESC | +6.1 | +9.4 | +3.5 | +8.1 |

`*` GR `n=4` runs out of memory at 30B with 8192 tokens per GPU; the paper estimates its overhead from a 4096-token-per-GPU run (step time 17.9-19.9%, memory 86-92%).

The reference-versus-optimized gap at 6B shows how much engineering the overhead numbers depend on (paper's Table 9):

| Method | Reference (plain PyTorch) step time / memory | Fastest step time / memory |
|---|---|---|
| mHC (n = 4) | +41% / +134% | +18% / +43% |
| Block AttnRes (N ≈ 8) | +74% / +101% | +7% / +12% |
| Gated Residual (n = 4) | +27% / +92% | +22% / +92% |
| ESC | not reported | +1% / +0% |

Where the overhead comes from, as the paper describes it:

- **Block AttnRes** is the cheapest base method once optimized, but reaching +7% from +74% requires the two-phase computation of Kimi Team et al. (2026) with batched pseudo-queries and a compiled phase, not just the architectural change.
- **mHC** overhead is dominated by memory traffic over the `n`-stream state and additional small kernels per sublayer; fused coefficient and stream-mixing kernels reduce its step-time overhead from 41% to 18% at 6B.
- **Gated Residual** is the simplest to implement, and plain PyTorch is already close to the fastest implementation (27% versus 22%). Most of its step-time overhead is extra computation rather than memory traffic: its low-rank controller adds about 17% to the baseline's parameters and about 15% to FLOPs per token at 6B, and this persists at larger scale because the controller rank grows with `d`.
- For the multi-stream methods, retaining the `n`-stream residual state of every layer for the backward pass is the main memory cost (38-89% peak memory at 30B); in memory-constrained settings this can force activation recomputation or smaller per-device batches, which adds time.

Accounting for the 30B per-step overhead reduces the 6B compute savings: mHC falls from 19% in training FLOPs to about 7.5% in wall-clock time, Block AttnRes from 14% to about 11%, and Gated Residual from 8% to about 5%, with almost no savings at 3B.

Caveats on the overhead numbers:

- They are dense-model measurements on GB300 GPUs without pipeline parallelism; the authors present them as a reference for overhead considerations, not a ground-truth ranking. Overhead may change with model configuration, scale, and parallelism strategy.
- Residual-stream operations cost scales with residual width `d` and depth rather than total capacity, so MoE models can show smaller overhead shares. The paper cites 6.7% training overhead for mHC on a 27B MoE and under 2% end-to-end inference overhead for Block AttnRes on a 48B-total/3B-active MoE as examples from the original papers, and notes that MoE step time is further dominated by expert routing and communication.
- The 30B GR `n=4` number is an estimate from a smaller token-per-GPU run, and some 6B measurements were taken in separate allocations (accurate to 1-2 points per the paper).

## 7. Inference overhead

The paper also measures inference latency at 6B and 30B parameters on a single GB300 in bf16 with random weights: prefill over `B` sequences of 8192 tokens, and decoding with a 2048-token context and batch sizes 1, 16, and 128. Key reported findings:

- Block AttnRes has the lowest inference overhead of the base methods in every regime (tied with mHC `n=4` for 1x8k prefill at 30B). At 30B it adds 4-5% in prefill and 6-7% in decoding.
- ESC adds no measurable inference overhead (between -3% and +1% across regimes in the paper's Appendix E).
- mHC `n=4` prefill overhead falls from +13-16% at 6B to +5% at 30B, and its decoding overhead roughly halves at batch sizes 1 and 16; its remaining cost is dominated by per-layer kernel launches and memory traffic, which matter less as the baseline step grows.
- Gated Residual `n=4` overhead is roughly unchanged from 6B to 30B: about +20% in prefill and +21-35% in decoding. Small-batch decoding is weight-bandwidth-bound, and GR's controller adds a fraction of parameters that does not shrink with scale.
- Using `n=2` streams with ESC lowers the prefill overhead of mHC and GR relative to `n=4` by about half to two-thirds at 6B, and at 30B lowers GR from +19-20% to +4% (mHC `n=4` already adds only +5%). In decoding, it lowers GR overhead at both sizes, but lowers mHC only at batch size 128 (from +21% to +17% at 6B and from +15% to +12% at 30B); at smaller batch sizes the two are within 2 points.
- Block AttnRes with `N ≈ 4` blocks and ESC is computationally cheaper than `N ≈ 8` in prefill (by 3 points at 6B and 3-4 points at 30B) and in decoding by 4-5 points at 6B when measured alongside it; at 30B the two decode at the same speed to within a point.

These are single-GPU, dense-model measurements with random weights, and the fastest implementation choice differs by method and regime (for example, mHC uses different kernels for prefill and decoding, and the paper reports the non-overlapped Block AttnRes implementation because overlapping Phase 1 increased decoding latency in its setting).

## 8. Embedding Skip Connections (ESC)

### 8.1 Mechanism

ESC adds the normalized token embedding `e = RMSNorm_E(u)` (with `u = E_t` the token embedding and one normalization shared across layers) to the residual stream before every layer after layer 0, through a learned scalar per layer:

- Single-stream baseline: `h_tilde^(l) = h^(l) + alpha_l * e` for `l = 1, ..., L-1`, with `h^(0) = alpha_0 * u`; layer 0 applies its attention and FFN without the normalized shortcut. The learned scalars `alpha_0, ..., alpha_{L-1}` are initialized to 1. This adds `L` scalars and one shared embedding normalization.
- mHC: per-stream gates `alpha_l` in `R^n`; the shortcut is injected once per layer ahead of the attention transport, so it conditions both the mHC controller and the persistent stream state. With `n = 2`, this adds `2L` scalar gates and one shared normalization.
- Gated Residual: per-stream, per-layer scalars `alpha_{l,i}` added to each stream before every layer; because GR streams are never mixed or decayed, each stream carries a learned depth-dependent amount of the embedding. This adds `nL` scalars and one shared normalization.
- Block AttnRes: one scalar `alpha_l` per layer, with cumulative coefficient `c_l = sum_{j=1..l} alpha_j` (`c_0 = 0`), added after depth routing and before sublayer normalization; block summaries accumulate only sublayer outputs. This adds `L` scalar gates and one shared normalization. The initial embedding remains in routed history as `b_0 = alpha_0 * u`, and the final depth read receives the shortcut `c_{L-1} * e` before output normalization.

### 8.2 Motivation: learned use of the token embedding

The original papers for mHC, Block AttnRes, and Gated Residuals each report substantial use of the token embedding or early-layer outputs. The paper checks this in its trained 20 TPP checkpoints at 500M, 3B, and 6B parameters using a fixed 131k-token held-out batch:

- **mHC:** unrolling the read, write, and mixing coefficients, the embedding's row-normalized coefficient is 2-7 times the uniform share at every depth and size, whereas at initialization it is below uniform.
- **Block AttnRes:** past the first block, the softmax weight on the embedding source is far below uniform (0-0.2 times, also at 100 TPP from 500M to 3B); each sublayer attends mostly to the most recent block.
- **Gated Residual:** one of the four streams has write gates below 0.05 at over 90% of sublayers at 500M and 3B, and at 64% of sublayers at 6B (gates are near 1 at initialization); because streams never mix, a stream with near-zero write gates keeps carrying the embedding.
- **Share of sublayer input:** decomposing each sublayer's input into per-source contributions, the embedding makes up 0.1-0.2% of the baseline's input in middle and late layers at 500M, versus 5-8% for Gated Residual, 3-6% for ESC, 0.4-0.9% for mHC, while Block AttnRes is at or below the baseline.

The paper concludes that Gated Residual preserves a substantial embedding component throughout the network, mHC routes toward the embedding but its contribution is diluted by growing sublayer outputs, Block AttnRes does not emphasize it, and ESC gives each layer an embedding share comparable to Gated Residual's at negligible cost. This analysis is observational: it measures coefficients and norm shares, not a causal mechanism for the loss gain.

### 8.3 Results

- **ESC alone:** matches the baseline with about 11% fewer training FLOPs at both 6B/20 TPP and 3B/100 TPP; measured wall-clock savings are 11-15%.
- **mHC:** two-stream mHC with ESC matches four-stream mHC from 500M parameters upward. At 30B it adds about 7% to step time and 23% to peak memory, versus 15% and 38% for four streams; its wall-clock savings are 13-20%, versus 7-9% for four-stream mHC. In training FLOPs, two-stream mHC with ESC saves the most of any method at every scale (18-25%, versus 18-20% for four-stream mHC).
- **Gated Residual:** two-stream GR with ESC matches or improves on four-stream GR at every scale from 500M parameters. At 30B it adds about 11% to step time and 44% to memory, versus about 19% and 89% for four streams; it saves 6-14% of wall-clock time, against at most 10% for four streams. In the paper's Appendix C.3, plain two-stream GR is already below the four-stream scaling curve at small scale (by 0.003-0.011 up to 1B at 20 TPP and at 500M at 100 TPP), and adding ESC leaves it 0.002-0.007 worse than plain `n = 2` there (close to run-to-run variation); at 3B, plain two streams are level with four at both horizons. With ESC, two-stream GR is below the four-stream curve at every size from 500M (by 0.004-0.009 in final loss), including 6B. In training FLOPs, two-stream GR with ESC saves 10-19% at every scale, versus 5-17% for four-stream GR.
- **Block AttnRes:** at 100 TPP, `N ≈ 4` blocks with ESC matches or improves on `N ≈ 8` at every scale while keeping half as many block summaries (0.022 lower loss at 500M, 0.015 at 1B, 0.002 at 3B); without ESC, `N ≈ 4` falls behind `N ≈ 8` at 1B and 3B by 0.007 and 0.009. At 20 TPP, `N ≈ 4` matches or beats `N ≈ 8` up to 1B and is 0.003 behind at 3B, and the paper reports no ESC benefit for Block AttnRes at that budget. At 3B, initializing all ESC scales to 1 degraded training, so the paper uses an initial scale of 0.65; the paper notes that whether the gain persists at larger scale and whether a more robust initialization could recover it requires further validation. `N ≈ 4` + ESC overhead at 30B is +3.5% step time and +8% memory, versus +4.5% and +9% for `N ≈ 8`.

### 8.4 Relation to prior work

The paper is explicit that ESC is not a new idea. The modded-nanogpt codebase (commit `e59ae87`, November 2024) and nanochat (commit `aa530cd`, January 2026) add the normalized embedding back into the residual stream before every block through learned per-layer scalars, together with a learned scalar on the stream itself. The paper's contribution is systematic evaluation up to 6B parameters with measured overhead and composition with residual-stream expansion methods. It distinguishes ESC from:

- **DenseFormer** (Pagliardini et al., 2024), which lets each block read a fixed learned depth-weighted average of all previous block outputs and the embedding; in the paper's 100 TPP 1x1 configuration, DenseFormer reaches a loss similar to ESC. ESC re-injects the token embedding itself rather than intermediate activations.
- **Value residual learning** (Zhou et al., 2024) and **SATFormer** (Gunasekaran et al., 2026), which add the first layer's attention values to later layers (with a context-dependent gate in SATFormer); ESC uses the embedding, not values.
- **TIDE** (Jaiswal et al., 2026), which adds new embedding tables injected by a depth-conditioned router (0.5-6B extra embedding parameters for a 1B model); ESC reuses the existing embedding table and adds one scalar per layer.

## 9. Evaluation guidance

A residual-stream expansion report that others can build on should state:

1. **The compute basis for every claim:** training FLOPs, wall-clock step time, or peak memory. The paper's headline example is mHC's 19% training-FLOP saving shrinking to about 7.5% wall-clock at 6B after overhead; reporting FLOPs alone overstates practical savings.
2. **The implementation:** reference PyTorch versus optimized kernels, which kernels, whether compilation is used, and whether overhead numbers are extrapolated (as with GR `n=4` at 30B). The reference-to-optimized gap is large for mHC and Block AttnRes.
3. **Model shape and parallelism:** dense versus MoE, width and depth, tokens per GPU, batch size, and whether pipeline or tensor parallelism is used; overhead scales with residual width and depth and can differ substantially in MoE settings.
4. **The learning-rate protocol:** whether each method was tuned or all methods reused the baseline learning rate. At 20 TPP the best rate can be 2-3 times lower than the baseline's, and comparing at the baseline rate can understate or distort the ranking.
5. **Seeds and variance:** the paper uses a single shared seed for most runs and measures seed variance only at 500M/100 TPP, where method gaps at the same seed vary by at most 0.01 against 0.007-0.015 seed-to-seed variation.
6. **Scale and horizon:** report TPP (20 versus 100 versus 500) and model size; gains, optimal learning rates, and overhead shares change with both.
7. **The exact configuration:** mHC-lite versus Sinkhorn mHC, number of streams `n`, number of blocks `N`, GR bottleneck rank `r`, ESC initialization scale (including the 0.65 exception at 3B), and whether ESC is applied per layer or per stream.
8. **The metric:** validation loss and BPB on held-out data are not downstream benchmark accuracy; report whichever is actually measured.

## 10. Limits and open questions

- **Single source, no replication.** This note summarizes one v1 preprint (arXiv:2612.36000v1, 21 December 2026). All numbers are the authors' reported results; none was independently replicated for this archive, and the paper's kernels or code were not inspected or executed here.
- **Single seed for most runs.** Only the 500M/100 TPP comparison uses three seeds; seed variance at other scales is not reported.
- **Dense models only.** No mixture-of-experts, no pipeline parallelism, one hardware family (GB300). The authors describe the overhead measurements as a reference, not a ground-truth quantitative comparison, and note that MoE overheads from the original papers are smaller.
- **Scale.** Models go up to 6B at 20 TPP and 3B at 100 TPP; behavior at frontier scale or much longer training is not established.
- **mHC is mHC-lite.** The results use the permutation-based mHC-lite parameterization with `n = 4`, not the original Sinkhorn-constrained mHC. Extensions such as xHC, SimpleHC, Single-Pass mHC, Multi-Head Attention Residuals, and Linear Depth Memory are mentioned in the paper's related work but not evaluated.
- **Learning-rate sensitivity is not fully explained.** The 2-3x lower optimal rate at 20 TPP is reported, and the shift largely disappears at 100 TPP; the mechanism behind the shift is not established in the paper.
- **Block AttnRes with ESC at 20 TPP does not improve over `N ≈ 4`**, and the 3B run needed an initial ESC scale of 0.65. Whether ESC narrows the block-count gap at larger scale, or whether a better initialization would recover the gain, is open.
- **Embedding-use analysis is observational.** Coefficients and input-share measurements show how trained models route the embedding, but they do not by themselves prove that the embedding path causes the loss gains.
- **Novelty of ESC.** The idea appears earlier in modded-nanogpt and nanochat; the paper's contribution is systematic evaluation and composition with residual-stream expansion, not the mechanism itself.

## 11. Related archive notes

- [mHC and residual-stream stabilization](../mhc-residual/README.md): Hyper-Connections, mHC, mHC-lite, and residual-stream stabilization.
- [Block Attention Residuals and ResFormer](../block-attention-res/README.md): AttnRes, Block AttnRes, name resolution, and value-residual ResFormer.
- [MHAR and MSAR](../mhar-msar/README.md): multi-head and multi-stream residual attention variants.
- [MUDD and MUDDFormer](../mudd-family/README.md): residual-connection and depth-attention designs in the same family.
- [Residual-stream foundations](../residual-foundations/README.md): residual connections, residual streams, skip scaling, and normalization placement.
- [YOCO and cross-layer KV-cache sharing](../yoco/README.md): SkipV1Former's value-head reuse, a different use of "skip".
- [Pretrain-index architecture](../pretrain-index/architecture/README.md) residual-normalization entries: [MHAR](../pretrain-index/architecture/residual-normalization/multi-head-attention-residuals-mhar.md), [LayerScale/CAIT](../pretrain-index/architecture/residual-normalization/layerscale-cait.md), [nGPT](../pretrain-index/architecture/residual-normalization/ngpt-hyperspherical-transformer.md), [Pre-LN RMSNorm](../pretrain-index/architecture/residual-normalization/pre-ln-rmsnorm.md), [zero-centered RMSNorm](../pretrain-index/architecture/residual-normalization/zero-centered-rmsnorm.md), and [dynamic Tanh/Derf](../pretrain-index/architecture/residual-normalization/dynamic-tanh-and-derf-norm-free.md).
- Root files: [INDEX.md](../INDEX.md) and [SKILL.md](../SKILL.md).

## 12. References

Primary source:

- Natalie Abreu, Artidoro Pagnoni, Maryam Fazel-Zarandi, Mike Lewis, Shruti Bhosale, Sujan Gonugondla, Shashank Rajput, *Residual Stream Expansion in Practice: Costs, Trade-offs, and Embedding Skip Connections*, [arXiv:2612.36000v1](https://arxiv.org/abs/2612.36000v1), 21 December 2026, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

Related primary works cited by the paper (taken from its bibliography; not separately retrieved or verified for this note):

- Defa Zhu et al., *Hyper-Connections*, arXiv:2409.19606.
- Zhenda Xie et al., *mHC: Manifold-Constrained Hyper-Connections*, arXiv:2512.24880.
- Y. Yang and J. Gao, *mHC-lite: You Don't Need 20 Sinkhorn-Knopp Iterations*, arXiv:2601.05732.
- Kimi Team et al., *Attention Residuals*, arXiv:2603.15031.
- Qwen Team, *On the Design of Qwen3.8-Next Architecture: Evaluation, Efficiency, and Training Stability*, arXiv:2608.30320.
- M. Pagliardini, A. Mohtashami, F. Fleuret, M. Jaggi, *DenseFormer: Enhancing Information Flow in Transformers via Depth Weighted Averaging*, arXiv:2402.02622.
- Z. Zhou, T. Wu, Z. Jiang, F. Obeid, Z. Lan, *Value Residual Learning*, arXiv:2410.17897.
- S. Gunasekaran, T. Wright, R. Zhu, J. Eshraghian, *SATFormer: Learning When to Use Early Value Residuals in Transformers*, Transactions on Machine Learning Research, 2026.
- A. Jaiswal et al., *TIDE: Every Layer Knows the Token Beneath the Context*, arXiv:2605.06216.
- K. Wang et al., *DepthBench: Measuring How Residual Connections Enable More Computational Depth*, arXiv:2609.32534.
- X. Zhang et al., *xHC: Expanded Hyper-Connections*, arXiv:2607.14530.
- C. Luo, Z. Cai, J. Hu, *Multi-Head Attention Residuals*, arXiv:2607.27230.
- X. Zhang et al., *On the Design of Hyper-Connections: Simplification, Stability, and Scalability*, arXiv:2611.05984.
- D. Gonzalez-Martinez et al., *Depth Memory*, arXiv:2610.18809.
- Keller Jordan et al., *modded-nanogpt*, commit `e59ae87` (November 2024).
- A. Karpathy, *nanochat*, commit `aa530cd` (January 2026).
