# Looped and recurrent transformers

*Original synthesis for the Intelligence Archive, 2026-12-20. This is a literature map, not a claim that all listed architectures are equivalent. No upstream code, datasets, weights, checkpoints, figures, or model artifacts are vendored. See `PROVENANCE.md` for exact versions, licenses, and verification limits.*

## Scope: two recurrence axes

**Depth-recurrent or looped transformers** reuse a shared block across iterations for the same token, increasing computation without adding a corresponding number of unique parameters. **Temporal latent-feedback transformers** carry a hidden state from one token position to the next, allowing earlier layers at the next position to access higher-level information computed for the preceding position.

Some recent systems combine both axes. Their training and serving costs should nevertheless be analyzed separately: looping multiplies per-token forward/backward work, while temporal feedback introduces cross-position dependencies and additional state to cache.

## Architecture map

| Family | Core idea | Representative sources | Qualification |
|---|---|---|---|
| Universal Transformer | Reuses weights across depth and can use adaptive halting | Dehghani et al., [1807.03819v3](https://arxiv.org/abs/1807.03819v3) | Recurrent depth, not specifically cross-token feedback. |
| Feedback Transformer | Exposes previous positions' representations to future computation | Fan et al., [2002.09402v3](https://arxiv.org/abs/2002.09402v3) | Cross-time/cross-layer memory; not simply repeated application of one shared block. |
| Looped Transformer as a programmable computer | Programs a looped transformer to execute iterative algorithms | Giannou et al., [2301.13196v1](https://arxiv.org/abs/2301.13196v1) | An expressivity result, not an LM training/scaling recipe. |
| Recurrent-depth language models | Prelude, shared recurrent block, and coda; depth can be increased at test time | Geiping et al., [2502.05171v2](https://arxiv.org/abs/2502.05171v2); Zhu et al., [2510.25741v6](https://arxiv.org/abs/2510.25741v6) | Often uses a recurrence distribution and truncated BPTT. |
| Full-bandwidth / latent feedback | Fuses the previous top-layer state with the next token embedding | Wang et al., [2608.08888v2](https://arxiv.org/abs/2608.08888v2) | A specific GLU fusion, not a universal latent-feedback equation. |
| Latent-feedback scaling | Adds a projected/RMSNorm previous state with multi-pass training | Huang et al., [2611.20404v1](https://arxiv.org/abs/2611.20404v1) | A different recurrence from full-bandwidth. |
| Attention Latent Feedback (ALF) | Lets sublayers read deeper previous-position outputs, with input injection | Xiong et al., [2611.31154v2](https://arxiv.org/abs/2611.31154v2) | A richer cross-position read path than one previous top-state vector. |
| LRT / T2MLR | Injects a selected source-layer state from the previous token | Huang et al., [2605.26797v2](https://arxiv.org/abs/2605.26797v2); Cai et al., [2607.15178v2](https://arxiv.org/abs/2607.15178v2) | Targeted temporal memory, often with parallel training or retrofitting. |
| LOTUS / looped latent CoT | Refines padded latent positions with a looped backbone and direct gold-CoT supervision | Fan et al., [2606.31779v2](https://arxiv.org/abs/2606.31779v2) | Combines depth looping with parallel latent supervision; not just next-token feedback. |

## Reported evidence and why it is not a leaderboard

The following are authors' reported preprint results, not independent replications for this archive:

- **Recurrent-depth scaling:** Geiping et al. report a 3.5B-parameter, 800B-token proof of concept and test-time reasoning up to a computation load described as equivalent to 50B parameters. Zhu et al. report Ouro 1.4B/2.6B models trained on 7.7T tokens with iterative latent computation and entropy-regularized depth allocation, with parity to up to 12B SOTA models on evaluated benchmarks. These are different protocols, not a controlled head-to-head comparison.
- **Iso-depth parameter sharing:** Schwethelm et al. fit a joint law over recurrence counts `r ∈ {1,2,4,8}` and report `φ = 0.459` (95% block-bootstrap CI `[0.41,0.53]`). At `r=4`, a 410M looped model is on par with a 580M non-looped model but incurs the training cost of a 1B non-looped model. `φ < 1` means partial, not full, parameter equivalence.
- **Forward/backward loops:** Xiong et al. study 592 runs over five sizes and `T ∈ {1,2,4,8,16}` with varying backward-loop count `B`. Their law can favor truncation when `T` is prescribed, but favors full BPTT when `T` and `B` are jointly optimized. At fixed size, the asymptotic allocation is approximately `T* ∝ C^0.24` and `D* ∝ C^0.76`; with free model size, the law favors no looping, while two fully trained loops come close to dense models with fewer parameters.
- **Stability and test-time saturation:** Parcae (Prairie et al., [2604.12946v1](https://arxiv.org/abs/2604.12946v1)) links instability to residual-state dynamics and constrains the injection parameterization. Its small-architecture results describe training recurrence/data power laws and a saturating exponential test-time decay rather than indefinite improvement.

## Recent critical and serving results

- Chandradevan & Ghosh ([2612.17704v1](https://arxiv.org/abs/2612.17704v1)) report that additional loops improve single-hop atomic accuracy in Ouro/Huginn but do not close a latent two-hop compositionality gap across 52,827 real-fact queries. The authors argue that current training recomputes from prompt-prefix states instead of reusing intermediate factual states across loops.
- Nain et al. ([2612.20448v1](https://arxiv.org/abs/2612.20448v1)) compare whole-loop removal with layer pruning at equal saved computation. At 25% saved computation, the reported mean score loss is 0.1–1.4 points for loop removal versus 14–42 points for layer pruning in almost all cases. These are model- and criterion-specific results.
- Wang & Xu ([2612.21667v2](https://arxiv.org/abs/2612.21667v2)) analyze channel dominance and cross-channel interactions in shared looped weights, cautioning that local predictability of a unit's next write does not imply dynamical closure over longer horizons.
- Zhang et al. (SinkLoop, [2612.26528v2](https://arxiv.org/abs/2612.26528v2)) report 63–68% reduction in prefix KV/prefill FLOPs with aligned shallow-prefill KV reuse, matching full-depth LongBench multi-hop F1 within paired confidence intervals and about 4x more concurrent 8K requests on one 40GB GPU in their setup. This is an approximate-serving result with an empirical copy-compatibility boundary, not a universal serving guarantee.

## Evaluation checklist

A meaningful comparison should report:

1. whether recurrence is across depth, across tokens, or both;
2. unique parameters, effective depth, training FLOPs, unique tokens, and inference FLOPs;
3. forward/backward loop counts, detach points, and activation memory;
4. exact decoding versus parallel/Jacobi approximations and speculative/stand-in decoding;
5. validation loss together with multi-hop, compositional, and out-of-distribution reasoning evaluations;
6. previous-state/KV cache memory, prompt-prefill cost, batch size, hardware, and quality under any serving approximation.

See `PROVENANCE.md` for the source register and license qualifications. ArXiv open access is not treated as a reuse license.
