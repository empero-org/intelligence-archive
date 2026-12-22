# MuonH and MuonC: norm projection versus corrected weight decay

This is an original secondary research note comparing two Muon variants that are often mentioned together: **MuonH** (Muon wrapped in Hyperball) and **MuonC** (Muon with corrected weight decay). It is not an independent implementation, training run, or benchmark reproduction. See [PROVENANCE.md](PROVENANCE.md) for exact paper and repository pins, licenses, and verification limits.

## Primary sources

- **Hyperball / MuonH:** Kaiyue Wen, Xingyu Dang, Kaifeng Lyu, Tengyu Ma, and Percy Liang, *Fantastic Pretraining Optimizers and Where to Find Them II: Hyperball Optimization*, arXiv:2606.16899v2, 25 October 2026, **CC BY 4.0**. [Abstract](https://arxiv.org/abs/2606.16899v2), [HTML](https://arxiv.org/html/2606.16899v2), [PDF](https://arxiv.org/pdf/2606.16899v2).
- **Corrected weight decay / AdamC:** Aaron Defazio, *Why Gradients Rapidly Increase Near the End of Training*, arXiv:2506.02285v1, 2 June 2025, **CC BY 4.0**. [Abstract](https://arxiv.org/abs/2506.02285v1), [HTML](https://arxiv.org/html/2506.02285v1), [PDF](https://arxiv.org/pdf/2506.02285v1). This paper defines **AdamC** and **SGDC**; it does not itself define a variant named MuonC.
- **Implementation:** [tonyf/muonium](https://github.com/tonyf/muonium) at commit `8d3d7c367faca061821b837f4375c53a7d5518b5`, **MIT** (`LICENSE.md`, Copyright 2011–2026 Dream3D, Inc.). It implements `muonh`, `normuonh`, `adamh`, `muonc`, and `adamc` as selectable update rules. This is a third-party implementation, not an official release from either paper's authors.

## What each variant changes

### MuonH: project weights onto a fixed Frobenius sphere

Hyperball is a wrapper around a base optimizer. For each constrained weight matrix `W`, it fixes a radius `R = ||W_0||_F` at initialization. Given a base update `u`, it normalizes `u` to unit Frobenius norm, takes a step of size `lr * R` in that direction, and projects the result back to radius `R`. The learning rate is therefore an angular step size, and the projection replaces weight decay.

The paper applies Hyperball to attention and MLP weight matrices in a pre-norm Transformer. Embeddings, normalization gains, and scalar parameters stay on a standard optimizer such as Adam. **MuonH** is Hyperball with Muon as the base optimizer; **AdamH** is Hyperball with Adam. In the muonium implementation, `muonh` ignores `wd` and cautious weight decay, and zero-initialized matrices have radius zero and do not move.

### MuonC: scale weight decay with the learning-rate schedule

Defazio's paper studies the rapid gradient-norm increase near the end of long training runs. It attributes the effect to an interaction between weight decay, normalization layers, and the learning-rate schedule. The proposed correction changes the weight decay coefficient from `lambda` to `lambda * lr / max_lr`, so the per-step decay becomes `lr^2 / max_lr * lambda` instead of `lr * lambda`. In the paper this is applied only to normalized layers, excluding the output layer, and is called **AdamC** for Adam and **SGDC** for SGD with momentum.

**MuonC** is the muonium implementation that applies the same corrected-weight-decay rule to Muon. It keeps weight decay rather than projecting onto a sphere. In the implementation, `muonc` scales `wd` by `lr / max_lr`; `max_lr` defaults to the group's learning rate at construction and must be set to the schedule's peak if the initial learning rate is not the maximum. MuonC still uses the optimizer's cautious-weight-decay path when enabled.

## Author-reported results

All numerical results below are author-reported and were not independently reproduced for this note.

### Hyperball / MuonH

- On 1.2B-parameter Qwen3-style models over Chinchilla ratios 1×–8×, the paper reports **20–30% token-equivalent speedup** for MuonH over weight-decay baselines, while MuonW alone gives about **10%**. The gap grows with training duration.
- On the Marin FineWeb-Edu speedrun benchmark, AdamH and MuonH are reported to match weight-decay baselines about **10% larger**.
- On Marin Ferries at 8B parameters over 159B tokens, MuonH reports a further **0.04 loss improvement** over the AdamW baseline, with manually chosen hyperparameters for both runs.
- On the modded-nanogpt Track 3 optimization benchmark, the paper reports AdamH at **3.2741** in 4,875 steps, MuonH at **3.2782** in 3,325 steps, NorMuonH at **3.2778** in 3,250 steps, and KL-SOAP-H at **3.2780** in 3,125 steps. These are step counts, not wall-clock comparisons.
- Across depth and width sweeps, the paper reports optimal-learning-rate drift of about **1.4×** for AdamH and MuonH, versus roughly **2–4×** for AdamW and MuonW.
- In an overtrained 130M-parameter data-scaling sweep, the fitted asymptote is **3.065** for MuonH versus **3.079** for MuonW.

### Corrected weight decay / AdamC

- On a 120M-parameter Llama 3 architecture model trained for 200B tokens on FineWeb-Edu, AdamC reports lower loss values and largely removes the late-training gradient-norm increase. Weight norms are reported to be more stable than under AdamW.
- On ImageNet ResNet-50 training with SGD momentum, SGDC eliminates the rapid end-of-training gradient increase, though a slower upward trend remains.
- The paper's theory covers one component of gradient-norm behavior and leaves open questions about remaining drift.

## Critical reading and limitations

- **They solve different problems.** MuonH constrains the Frobenius norm of each matrix and replaces weight decay with a projection. MuonC keeps weight decay and changes its schedule scaling. They are not interchangeable, and the papers do not report a head-to-head MuonH-versus-MuonC comparison.
- **MuonC is an implementation extrapolation.** Defazio's paper defines AdamC and SGDC, not MuonC. The MuonC rule comes from the muonium implementation applying the AdamC correction to Muon. Its behavior on Muon is not directly established by the paper's Adam and SGD experiments.
- **Hyperball's assumptions matter.** The paper uses a Frobenius-norm constraint rather than a spectral-norm constraint for computational cost. It argues this is reasonable when the stable rank is high, but a spectral variant is left as a direction for cases where singular values concentrate. The paper applies the constraint only to matrix parameters; embeddings, gains, and scalars stay on Adam.
- **Implementation caveats.** MuonH ignores weight decay and cautious weight decay in muonium, and zero-initialized matrices do not move. MuonC requires `max_lr` to be set correctly for the schedule; a warmup from zero or a non-peak initial learning rate can otherwise mis-scale the decay. Muonium's default cautious weight decay is on, so comparisons should state whether it is enabled.
- **Evidence is author-reported.** Hyperball's results are on specific Qwen3-style, Marin, and modded-nanogpt setups. The corrected-weight-decay results are on a 120M Llama 3 run and ResNet-50. Neither was independently replicated for this note, and no training was run.
- **No official code release was identified for either paper in the reviewed sources.** Muonium is a third-party MIT implementation. No upstream code, data, weights, checkpoints, figures, or logs are vendored here.

## Rights and reproduction boundary

Both papers are **CC BY 4.0**. The muonium repository is **MIT** at the pinned commit. This note is original commentary with attributed claims and outbound links only; it does not relicense the papers, the repository, or other third-party material. See [PROVENANCE.md](PROVENANCE.md) for exact versions, hashes, and license checks.

## Attribution

Cite Kaiyue Wen, Xingyu Dang, Kaifeng Lyu, Tengyu Ma, and Percy Liang, *Fantastic Pretraining Optimizers and Where to Find Them II: Hyperball Optimization*, arXiv:2606.16899v2, 25 October 2026; and Aaron Defazio, *Why Gradients Rapidly Increase Near the End of Training*, arXiv:2506.02285v1, 2 June 2025. Preserve the paper, repository, commit, and license details in [PROVENANCE.md](PROVENANCE.md).
