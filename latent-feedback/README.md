# Latent feedback for language models

*Original synthesis for the Intelligence Archive, 2026-12-20. No upstream code, datasets, weights, checkpoints, figures, or model artifacts are vendored. See `PROVENANCE.md` for exact source versions, licenses, and verification limits.*

## Scope and terminology

Here **latent feedback** means feeding a continuous hidden state from one autoregressive position into the computation of a later position. It is an architecture, training, and serving family—not one standardized algorithm. The recent language-model papers use related but different recurrence and fusion rules.

This term should not be confused with:

- **RLHF/RLAIF or preference feedback:** feedback from people or a reward model used to optimize a policy.
- **Activation steering:** adding or modifying a direction in a model's residual stream; see [Activation Steering](../activation-steering/README.md).
- **Energy-based fine-tuning:** feature matching and on-policy rollouts; see [Energy-Based Fine-Tuning](../energy-based-fine-tuning/README.md).
- **Latent reward modeling:** learning a reward or preference signal in a representation space. That is a different problem from recurrent hidden-state feedback.

The phrase also has unrelated uses in control systems, communications, and robotics. This note is scoped to transformer language models.

## Core recurrence and the full-bandwidth fusion

A standard decoder samples a token from its top-layer state. The next position receives the embedding of that sampled token; the previous top-layer state is not normally fed back into the bottom of the stack.

The *Full-bandwidth transformer* paper (arXiv:2608.08888v2) writes the recurrence as

```text
h_t^L = f_theta(e_t ⊗ h_(t-1)^L; C)

e_t ⊗ h_(t-1)^L = W^H h_(t-1)^L ⊙ σ(W^G e_t)
```

where `e_t` is the embedding of the token decoded from the preceding top state, `C` is the preceding context/KV cache, and `W^H` and `W^G` are `D × D` matrices. The hidden state occupies the value pathway, while the token embedding enters through a multiplicative gate. This is the paper's specific gated fusion, not a universal definition of latent feedback.

At inference, the preceding top state has already been computed. The paper reports that the additional work is two `D × D` matrix multiplications, less than 1% of a forward pass in its setup, and that the ordinary transformer stack and language-modeling objective are retained. That claim does **not** make the mechanism free in memory or automatically supported by every serving system: the previous top state still needs to be stored and managed.

Training is a separate issue. The full-bandwidth paper uses a scheduled multi-pass objective, introduces feedback late in pretraining, and mixes deeper feedback passes for stability. Simply adding the recurrence to an untrained or existing checkpoint is not the same training recipe.

## Recent variants and reported evidence

The following are **authors' reported preprint results**, not independent replications performed for this archive. Model sizes, data, training schedules, and evaluation protocols differ; the numbers should not be treated as a controlled leaderboard.

| Paper | Mechanism | Reported result to retain with its qualifications |
|---|---|---|
| *Full-bandwidth transformer* (2608.08888v2) | GLU fusion of the previous top state and next token embedding | 1B models trained on up to 400B tokens; reports improved validation loss, 5-shot language modeling, math/coding and instruction-tuned performance, and matching or approaching a standard transformer trained with roughly 1.5× more tokens. |
| *Latent Feedback Is a Compute and Data Amplifier* (2611.20404v1) | Additive projected/RMSNorm feedback with a multi-pass training schedule | Fits on 60M–271M models and tests at a held-out 778M; reports at most 48% compute and 47% unique-data savings in its grid, with an explicit scarce-unique-data exception. |
| *Feedback Shortcut* (2611.28227v1) | MTP-head stand-ins plus pipelined correction for speculative decoding | At 135M and 780M, reports 2.4–2.8× decoding acceleration with about 2% additional training compute and within `10^-4` bits per byte of exact decoding on Paloma. |
| *The Temporal Residual* (2611.29843v1) | A second residual stream, read and written by every sublayer and carried across tokens | Adds 2,752 parameters to a 4.2B model; reports benchmark gains after retrofitting to Qwen3.5-4B-Base and a specific filler-training GSM8K result (21% to 40% with no visible reasoning). |
| *Attention Latent Feedback* (2611.31154v2) | Every sublayer attends to deeper outputs of the previous position, with an input-injection path | Across MoE models up to 4.0B, reports 0.022–0.024 nats lower held-out loss and about 1.1% decoding FLOP overhead; on MoE-4.0B reports average downstream accuracy from 45.1% to 47.0% over 17 benchmarks. |

The exact pins and license notices for all five papers and the linked implementations are recorded in `PROVENANCE.md`.

## What the evidence does not establish

- It does not establish a universal compute, data, or quality advantage. The scaling paper itself finds a regime where unique data is scarce relative to model size and the advantage does not apply as claimed.
- It does not establish that all latent-feedback variants are interchangeable. The GLU fusion, additive projected state, temporal residual, and ALF read paths have different parameter and serving costs.
- The temporal-residual GSM8K result is specific to its filler-token training and carried-state intervention. It is not evidence that every language model performs hidden reasoning, and it is not a claim about consciousness or sentience.
- No independent replication was run for these papers. The linked upstream repositories are recorded in `PROVENANCE.md` rather than copied into this archive.

## Serving and evaluation questions

A latent-feedback implementation should explicitly answer:

1. Where is the previous top-layer state cached, and what is the additional memory per sequence?
2. Are training and inference using the same feedback path and pass schedule?
3. If speculative decoding is used, what stand-in replaces a not-yet-computed preceding state, and what quality is served?
4. Are speedups measured against exact decoding at the same quality, batch size, and hardware?
5. Does the serving engine have a version-pinned implementation, or is this only a research prototype?

See `PROVENANCE.md` for the primary sources and the distinction between arXiv open access and a reuse license.
