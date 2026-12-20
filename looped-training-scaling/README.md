# Training and scaling looped and latent-feedback transformers

*Original synthesis for the Intelligence Archive, 2026-12-20. This note focuses on training algorithms, compute/data scaling, stability, and implementation provenance. It does not report new training runs. See `PROVENANCE.md` for exact source versions, licenses, code pins, and verification limits.*

## 1. Recurrence and gradient accounting

A common looped language-model design has a prelude, a shared recurrent block, and a coda:

```text
s_0 = P(x)
s_t = Φ_theta(s_(t-1), s_0)    for t = 1, ..., T
p = C(s_T)
```

The prelude and coda run once; the shared block runs `T` times. Xiong et al. denote the forward-loop count by `T` and the number of loops through which gradients flow by `B`. Thus `(T,B) = (T,T)` is full BPTT, `B < T` is truncated BPTT, and `(1,1)` is the non-looped baseline. Evaluation always runs all `T` loops.

In their FLOP accounting, a forward loop costs one unit and a backward loop costs two. Truncation therefore saves backward compute and activation memory, but detaching the state introduces biased gradients. Reporting only a final validation loss hides this trade-off.

## 2. Truncated BPTT: conditional, not universally optimal

| Study | Reported finding | Qualification |
|---|---|---|
| Schwethelm et al., [2604.21106v4](https://arxiv.org/abs/2604.21106v4) | Truncated BPTT lowers validation loss in their runs but lowers the recurrence-equivalence exponent from roughly `0.45` to `0.38`. | They interpret the loss improvement as partly coming from more tokens/a wider compute optimum, while each recurrence becomes less valuable in unique-parameter terms. |
| Xiong et al., [2610.26030v2](https://arxiv.org/abs/2610.26030v2) | With `T` prescribed, the fitted law can favor truncation; at `T=8` it predicts about `33–35%` compute savings at equal optimized loss. With `T` and `B` jointly optimized, full BPTT is favored. | Matched-compute runs favor fewer fully trained loops over more loops with truncated gradients. The paper is limited to dense models, validation loss, and `T ≤ 16`. |

**Practical rule:** report `T`, `B`, the detach point, activation memory, and whether the forward count was prescribed or optimized. Do not generalize a truncation result without those details.

## 3. Parallel and approximate training methods

Exact token-level recurrence can serialize sequence processing. The literature uses several approximations or alternative supervision schemes:

| Method | Mechanism | Cost/quality trade-off to retain |
|---|---|---|
| Multi-pass latent feedback | Full-bandwidth uses scheduled multi-pass training; the scaling paper uses a no-feedback first pass and later feedback passes, with loss/gradient on the last pass; ALF uses two parallel training passes. | Approximates the recurrent computation without exact sequential unrolling. Pass count, write-back/detachment rules, and train/inference consistency matter. |
| LRT interleaved parallel training | [2605.26797v2](https://arxiv.org/abs/2605.26797v2) initializes a full-sequence KV/recurrent-state buffer, then refines disjoint interleaved position subsets with write-back. | Default `S=2` costs approximately `2x` ideal token compute. It provides recurrent-memory-aware supervision without exact token-by-token unrolling. |
| LOTUS parallel latent supervision | [2606.31779v2](https://arxiv.org/abs/2606.31779v2) refines padded latent blocks with a looped backbone and applies cross-entropy through the LM head to gold CoT tokens. | Direct position-aligned supervision addresses sequential latent generation and grounding; reported 3B-scale and latency claims are setup-specific. |
| Retrofitted recurrence and curricula | [2511.07384v1](https://arxiv.org/abs/2511.07384v1) uses pretrained initialization, a Poisson–lognormal recurrence-depth curriculum, optimizer/layer choices, and data healing/mixtures. | Can reduce retrofit cost and preserve general performance, but training remains more FLOPs-intensive per parameter and native adaptive stopping remains open. |
| Parcae stability training | [2604.12946v1](https://arxiv.org/abs/2604.12946v1) constrains injection parameters through a negative-diagonal/discretized parameterization and uses per-sequence depth sampling. | Addresses residual explosion and loss spikes; scaling evidence is at small model sizes with explicit limitations. |
| ParaRNN | [2510.21450v2](https://arxiv.org/abs/2510.21450v2) solves nonlinear RNN recurrences with Newton iterations and parallel reductions. | Reports up to `665x` speedup over naive sequential application and 7B LSTM/GRU language models. It is an RNN training technique, not a drop-in transformer-attention method. |

These methods are not automatically exact fixed-point solvers. Their quality depends on the approximation, supervision, and whether training and inference use the same recurrence schedule.

## 4. Scaling evidence

| Study | Reported result | Important qualification |
|---|---|---|
| Geiping et al., [2502.05171v2](https://arxiv.org/abs/2502.05171v2) | 3.5B parameters, 800B tokens; test-time reasoning improves up to a computation load described as equivalent to 50B parameters. | Proof of concept on reasoning benchmarks, not a general compute-optimal law. |
| Zhu et al. (Ouro), [2510.25741v6](https://arxiv.org/abs/2510.25741v6) | Ouro 1.4B/2.6B, 7.7T tokens, iterative latent computation and entropy-regularized depth allocation; parity with up to 12B SOTA models on evaluated benchmarks. | Authors' claims; no controlled iso-FLOP law in the verified abstract. HTML full text was unavailable. |
| Schwethelm et al., [2604.21106v4](https://arxiv.org/abs/2604.21106v4) | 116 runs over `r ∈ {1,2,4,8}` and roughly 50x compute; `φ=0.459`, CI `[0.41,0.53]`. At `r=4`, 410M looped is on par with 580M non-looped but costs like a 1B non-looped model. | `φ<1` means partial parameter equivalence. Truncated BPTT gives `φ≈0.38`; hyperconnections give `φ≈0.65`. Downstream reasoning relationships remain unresolved. |
| Xiong et al., [2610.26030v2](https://arxiv.org/abs/2610.26030v2) | 592 runs, five sizes from about 58M to 919M, `T ∈ {1,2,4,8,16}` and varying `B`. At fixed size, asymptotic allocation is approximately `T* ∝ C^0.24`, `D* ∝ C^0.76`. With free size, the law favors no looping; two fully trained loops nearly match dense models with 27–32% fewer non-embedding parameters. At +8% compute, the looped model reports 0.007 nats lower loss. | Different effective-parameter form with saturation; dense models, validation loss only, and `T ≤ 16` are explicit limitations. |
| Prairie et al. (Parcae), [2604.12946v1](https://arxiv.org/abs/2604.12946v1) | At 140M/370M, optimal recurrence and tokens follow approximate power laws (`γ_mu ≈ 0.40`, `γ_D ≈ 0.78`); test-time loss follows a saturating exponential. Up to 1.3B, reports +2.99 CORE and +1.18 Core-Extended under fixed parameter/data budgets. | Small-architecture scaling and stability evidence, not a universal result. |
| Huang et al. (LRT), [2605.26797v2](https://arxiv.org/abs/2605.26797v2) | 1.3B/2.1B nanochat-style models; approximately `2x` ideal token compute for interleaved training; improved BPB/CORE at matched effective compute and about `9%` decoding latency overhead. | Specific backbone, data, optimizer, and evaluation protocol; not a production-scale replication. |
| Huang et al. (latent-feedback scaling), [2611.20404v1](https://arxiv.org/abs/2611.20404v1) | Fits 60M–271M models and checks a held-out 778M prediction; reports maximum 48% compute and 47% unique-data savings in its grid. | Explicit scarce-unique-data exception; different recurrence from full-bandwidth. |

The scaling laws are not directly interchangeable. Schwethelm uses an unsaturated `r^φ` effective-parameter form over the studied range; Xiong uses a saturating `g(T,B)` coefficient and separate forward/backward compute accounting; Parcae adds a test-time decay term. Architecture, optimizer, data, compute accounting, and baseline choice all affect the fitted exponents.

## 5. Implementation and reproducibility map

Commits below are pins, not claims of current maintenance. No upstream code is vendored. License metadata should be checked against the actual repository license before reuse.

| Project | Repository and commit | License / qualification |
|---|---|---|
| Recurrent-depth pretraining | [seal-rg/recurrent-pretraining](https://github.com/seal-rg/recurrent-pretraining), `1ea7220ec7eb42d13e89db0663df254d0bcdc28e` | Apache-2.0; paper-linked pretraining/inference code. |
| Retrofitted recurrence | [mcleish7/retrofitting-recurrence](https://github.com/mcleish7/retrofitting-recurrence), `e21042a6f4708b9f1ad2ca1f767948debe5a9289` | Apache-2.0; paper-linked code. |
| Think-at-Hard | [thu-nics/TaH](https://github.com/thu-nics/TaH), `78ddf9a2c25713fced03a736c5746161f6ee590c` | Apache-2.0; repository description names an ICML'26 title, so check paper-version correspondence. |
| Iso-depth scaling | [kschwethelm/looped-lm-scaling](https://github.com/kschwethelm/looped-lm-scaling), `46d8cc8fc71b4181e5171e8b42d8e5273e4f6c9a` | MIT; paper-linked code. |
| LOTUS | [yingfan-bot/lotus](https://github.com/yingfan-bot/lotus), `eb77e2f7909c5006f58ff0ad7cd6629b942caa9e` | MIT; paper-linked code. |
| ParaRNN | [apple-aiml-research/ml-pararnn](https://github.com/apple-aiml-research/ml-pararnn), `513d75dade40843bb27ac4a521969997188b5459` | GitHub reports `NOASSERTION`; inspect the actual license. The paper's `apple/ml-pararnn` link redirects here. |
| Parcae | [sandyresearch/parcae](https://github.com/sandyresearch/parcae), `4b86c2a34f6e8ca40d2f5e0bd3fc7925bf3db062` | MIT metadata; found through GitHub search, so official linkage should be verified before calling it the official release. |
| SinkLoop | [Joey-Zhang04/SinkLoop](https://github.com/Joey-Zhang04/SinkLoop), `033e155f2f12bb2293e9cbef507699d61e4ee71f` | Paper-linked repository; GitHub reports `NOASSERTION`, so inspect the license directly. |
| Attention Latent Feedback | [xjxyys/ALF](https://github.com/xjxyys/ALF), `384a7968b7cf7602af23a33ac26f344e81cde0b6` | MIT; ALF authors' JAX implementation. |
| Third-party full-bandwidth implementation | [lucidrains/x-transformers](https://github.com/lucidrains/x-transformers), `a6a46c6e02646129716da7da2542242ae0d969ca` | MIT; third-party, not represented as the paper authors' official release. |

## 6. Evaluation priorities

- Compare depth recurrence and temporal feedback at matched effective depth, unique parameters, training FLOPs, unique tokens, inference FLOPs, and cache memory.
- Report full versus truncated BPTT with gradient/activation diagnostics, not just loss.
- Track residual/state norms, loss spikes, and stability at deeper recurrence and in MoE models.
- Evaluate multi-hop and compositional reasoning alongside validation loss; recent work shows that atomic accuracy can improve while composition fails.
- Separate exact decoding, parallel/Jacobi approximations, shallow prefill, KV reuse, and speculative stand-ins; evaluate quality and serving cost together.
- Extend beyond current model/loop caps and independently replicate promising scaling claims.

## Evidence limits

No training runs, checkpoint evaluations, or serving benchmarks were repeated for this archive note. Numerical claims are authors' reports from the pinned preprints. Implementation links are provided for reproducibility, not as endorsements or relicensing of upstream code.
