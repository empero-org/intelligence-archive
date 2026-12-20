# YOCO: You Only Cache Once

*Original synthesis for the Intelligence Archive, 2026-12-20. This note covers the language-model architecture introduced by Sun et al. It is not about the unrelated robotics, calibration, dataset, or hardware uses of the YOCO acronym. See `PROVENANCE.md` for exact source versions, licenses, code pins, and verification limits.*

## Architecture

YOCO (**You Only Cache Once: Decoder-Decoder Architectures for Language Models**, [arXiv:2405.05254v2](https://arxiv.org/abs/2405.05254v2)) splits an `L`-layer Transformer into two `L/2`-layer parts:

1. **Self-decoder:** lower layers use efficient causal self-attention, such as gated retention or sliding-window attention. Its state/cache is bounded by the window or recurrent-state size rather than stored independently for every layer and sequence position.
2. **Cross-decoder:** upper layers use global cross-attention. The self-decoder's final hidden state is projected into shared global keys and values, which all cross-decoder layers reuse through causal cross-attention.

In the paper's notation:

```text
K̂ = LN(X_(L/2)) W_K,    V̂ = LN(X_(L/2)) W_V
Q̂^l = LN(X^l) W_Q^l
Y^l = Attention(Q̂^l, K̂, V̂) + X^l
```

Both parts use causal masking. The cross-attention is compatible with grouped-query attention, and the model remains autoregressive.

## What “cache once” means

The global KV cache is produced once and shared by all cross-decoder layers. It does **not** mean that every layer has only one cache tensor: the self-decoder still needs bounded local/window or recurrent state.

The paper summarizes inference cache memory as approximately:

| Model | KV-cache memory |
|---|---:|
| Standard Transformer | `O(L N D)` |
| YOCO | `O((N + L) D)` in the table; approximately `O(N D)` for the dominant global cache at long sequence lengths |

Here `N` is sequence length, `L` is layer count, and `D` is hidden dimension. The self-decoder's bounded local state is why the expression should not be read as “one cache for the whole model.”

The paper reports attention-prefill complexity changing from `O(L N² D)` to `O(L N D)`, with early exit before the cross-decoder for prompt processing. This is an exact architectural property claimed for the original decoder–decoder computation. It is different from later methods that **approximate or fill** late-layer caches and can change output quality.

## Reported original results

The following are authors' reported results, not independent replications for this archive:

- A 3B-class model with 2.8B non-embedding parameters, 26 layers, hidden size 3072, grouped-query attention (24 query heads / 8 KV heads), and gated retention; the reported training budget was 1.6T tokens.
- Comparable validation/downstream performance to strong Transformer baselines over model sizes from 160M to 13B in its scaling setup.
- Extension to 1M context with near-perfect single-needle retrieval. Multi-needle accuracy at 128K was `0.98, 0.98, 0.84, 0.56` for `N=1,2,4,8`, so the result should not be generalized to arbitrary multi-needle tasks.
- In its H100 profiling setup, 1M-context inference memory of 12.4GB versus `9.4x` for the Transformer comparison; 512K prefill below 6 seconds versus about 180 seconds; and 512K-query throughput of 43.1 versus 4.5 tokens/s.

These measurements depend on the implementation, kernels, batch size, hardware, and baseline configuration. They are not universal speedup guarantees.

## Why later work is needed

YOCO establishes a useful separation between **global cache storage** and **local sequence modeling**. Later research extends that separation in different directions:

- **YOCO++** adds weighted KV residual connections to recover capacity at the same cache footprint.
- **Universal YOCO** confines recursive computation to the self-decoder so the global cache does not grow with recursion depth.
- **CLSA** shares a sparse routing index in addition to the KV cache.
- **HySparse2** combines full-attention-only KV bridging with token-level sparse reuse and a forced local window.
- **FusedKV / FusedKV-Lite** reconstruct caches from multiple source layers, with different I/O and quality trade-offs.
- **SkipV1Former** reuses first-layer Value heads; **SambaY** shares SSM memory through gated memory units.
- **RidgeFill** approximates late-layer caches with training-free ridge maps and requires careful quality evaluation.

These are related but not interchangeable methods. This PR focuses on the original architecture; the related papers are named here only to define the research boundary.

## Evaluation checklist

For a YOCO or related cache-sharing result, report:

1. the exact self-decoder/cross-decoder layout and which layers store or reconstruct K/V caches;
2. global cache size, local window/recurrent state, and any additional projection or fusion I/O;
3. prefill early-exit behavior separately from approximate cache filling;
4. model size, training tokens/FLOPs, context length, KV-head configuration, batch size, and hardware;
5. long-range retrieval and loss on tokens that depend on distant context, not only average token loss;
6. exact decoding versus approximate decoding, including generation agreement and confidence intervals.

See `PROVENANCE.md` for the original paper and code license. ArXiv open access is not treated as a reuse license.
