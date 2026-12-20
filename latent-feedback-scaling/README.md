# Latent-feedback scaling and decoding

*Original synthesis for the Intelligence Archive, 2026-12-20. This note covers two specific papers: the compute/data-amplifier study and Feedback Shortcut. It is not a general serving benchmark. See `PROVENANCE.md` for exact versions, licenses, and verification limits.*

## Two recurrences should not be conflated

The *Latent Feedback Is a Compute and Data Amplifier* paper uses an additive, projected-state recurrence. In its notation, pass `p` produces

```text
u_t^(p+1) = e_t + W · rms(h_(t-1)^(p))
h_(t-1)^(p) = f(u_(t-1)^(p))
```

The first pass has no feedback, `u_t^(1) = e_t`. During training, the loss and gradient are computed only on the last pass. This is different from the full-bandwidth paper's gated linear fusion of a previous top state with the next token embedding. The equations, parameter costs, and training schedules should be reported separately.

## Compute and unique-data comparison

The scaling study compares a standard transformer with a latent-feedback transformer across model sizes, unique-data amounts, and repetition budgets. Its reported configuration uses `p = 0.15`, where `p` is the probability of taking the one-pass update; it is not a feedback strength. The paper reports an additional training-cost factor of approximately `c = 1.20–1.27` across its four sizes.

The authors' main findings are:

- With unique data fixed, latent feedback reaches a standard transformer's loss with less compute in the evaluated regime.
- With epochs fixed, it reaches that loss with less unique data.
- Both savings grow with unique data per parameter and with repetition.
- There is an explicit exception when unique data is scarce relative to model size; the claimed amplification should not be applied unconditionally.
- At most, the paper reports **48% compute savings** and **47% unique-data savings** in its grid. These are maxima for the studied settings, not guaranteed savings for other models or datasets.
- A law fitted on models from 60M to 271M parameters is reported to predict losses at a held-out 778M size within 0.3% and the gap between the models within 0.05%. That is a scaling-law prediction/check, not a universal law or an independent replication.

The paper also describes a standard-transformer KV cache plus one additional vector per token for the feedback state. Prompt prefill can require additional passes even though autoregressive decoding already has the preceding top state. Memory and prefill costs therefore belong in any comparison.

## Why speculative decoding needs special handling

Standard speculative decoding drafts several tokens and verifies them in one parallel forward call. With latent feedback, a drafted position needs the preceding position's **top-layer state**. That state is computed sequentially, so it is not available for every drafted position in the same parallel call. A stand-in is required, and training or inference with that stand-in can change the quality served.

This is a different issue from simply caching more state. The general background on speculative and multi-token decoding is in [Inference systems](../inference-systems/README.md); the latent-feedback-specific dependency is the reason the usual verification assumption needs modification.

## Feedback Shortcut

*Feedback Shortcut: Speculative Decoding for Latent Feedback Transformers* (arXiv:2611.28227v1) proposes two mechanisms:

1. **State alignment:** train a lightweight projection from multi-token-prediction head states to stand-ins, leaving the base model training untouched.
2. **Pipelined correction:** re-evaluate each proposed token using its predecessor's newly computed state, with the correction placed inside the verification pass of subsequent drafts in speculative decoding.

The paper defines an exact-decoding quality ceiling and separates the quality gap caused by stand-ins from other approximation effects. Its reported results at 135M and 780M scales are:

- within `10^-4` bits per byte of the exact-decoding ceiling on Paloma;
- **2.4–2.8×** decoding acceleration with about **2%** additional training compute;
- at large batch sizes, skipping correction still preserves transformer speed and over **80%** of latent feedback's gains.

These are the authors' results for their models and protocol. They do not establish a universal speedup, do not make an approximate stand-in equivalent to exact decoding, and do not verify support in a particular production engine.

## Evaluation checklist

For a new latent-feedback scaling or serving result, report:

- the exact recurrence and whether it matches the full-bandwidth, additive, temporal-residual, or ALF design;
- model size, unique tokens, epochs, total training FLOPs, and the feedback-pass schedule;
- previous-state cache memory and prompt-prefill cost;
- exact-decoding quality separately from speculative/stand-in quality;
- batch size, hardware, speculative decoding proposal length, correction depth, and acceptance policy;
- a matched standard-transformer baseline tuned under the same data and compute rules.

## Evidence limits

No training runs were repeated for this archive note. The numerical claims above are attributed to the pinned preprints, and their experimental setups are not held constant across papers. No production-engine compatibility is asserted without a version-pinned implementation.
