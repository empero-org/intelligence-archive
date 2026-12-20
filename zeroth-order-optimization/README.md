# Zeroth-Order Optimization — Training Without Gradients

*Archive note: original synthesis for the Intelligence Archive,
2026-12-20. No upstream code is vendored; see `PROVENANCE.md`.*

Zeroth-order (ZO) optimization estimates gradients from function
*values* only — forward passes, no backward pass, no autograd.
The payoff is memory: inference-level memory instead of
optimizer-state-plus-activations. The cost is sample efficiency:
classical theory says ZO gradient estimates degrade with
dimension. The research below is about how far that cost can be
pushed back for neural networks.

## The core estimator

Simultaneous Perturbation Stochastic Approximation (SPSA, Spall
1992) perturbs **all coordinates at once** with one random vector
`z` and forms a gradient estimate from two function evaluations,
regardless of dimension:

```
ĝ = [L(θ + εz) − L(θ − εz)] / (2ε) · z
```

versus the 2n evaluations of coordinate-wise finite differences.
MeZO uses Gaussian `z ~ N(0, I)` (the original SPSA used
Bernoulli ±1 perturbations). The estimate is a rank-1 reconstruction
that becomes exact as `ε → 0`.

## MeZO — fine-tuning with forward passes only

Malladi et al., "Fine-Tuning Language Models with Just Forward
Passes" (arXiv:2305.17333, NeurIPS 2023). MeZO is in-place
ZO-SGD: it stores one seed and regenerates the perturbation vector
on demand, so it needs inference-level memory (naive ZO-SGD stores
the full vector — 2× inference memory; whole-matrix perturbation
still adds up to the largest matrix's memory, 0.86 GB for
OPT-66B's embedding).

Reported results: 30B-parameter fine-tuning on a single A100
80 GB (vs. 2.7B for Adam backprop), up to 66B, up to 12× memory
reduction, and within 1% of backprop fine-tuning on 7 of 11 tasks
(OPT-13B). It works with LoRA/prefix tuning and on
non-differentiable objectives. **Crucially, MeZO is a fine-tuning
method**: its theory assumes pre-trained weights plus a task
prompt, with rates depending on local effective rank, not raw
dimension. It does not claim pretraining from scratch.

## MeZO-SVRG — variance reduction

Gautam et al. (arXiv:2404.08080) add SVRG-style control variates:
a periodic full-batch snapshot `θ̄` corrects minibatch estimates,
fixing MeZO's small-batch instability and prompt dependence.
Reported: up to 7B prompt-free fine-tuning, up to 20% accuracy
gain over MeZO (paper's wording; relative vs. absolute unclear),
2× fewer GPU-hours to MeZO's peak, ≥2× memory saving vs.
first-order methods. Still fine-tuning only.

## EGGROLL — hyperscale evolution strategies

Sarkar et al., "Evolution Strategies at the Hyperscale"
(arXiv:2511.16652). Instead of dense Gaussian weight
perturbations, EGGROLL uses **rank-r perturbations**
`E = (1/√r)·A·Bᵀ`, cutting storage from `mn` to `(m+n)r` per
layer, with counter-based RNG and batched low-rank adapters that
share base activations in one forward pass. The aggregate update
can still be full rank (rank `min(Nr, m, n)`). Claims: ~100×
speedup, up to 91% of batch-inference throughput.

Pretraining evidence is narrow: a custom int8 GRU (6 layers,
256 dim) on character-level minipile reached 3.40 vs 3.58
bits/byte for a backprop Transformer — at ~180× the backprop
GPU-hours, with population up to 1,048,576. The paper itself
states two-point ZO is unsuitable for pretraining; its
post-training results (RWKV-7 up to 14B, competitive with GRPO)
are the stronger claim.

## Two families: weight vs. activation perturbation

- **Weight perturbation**: perturb `θ`, finite-difference the
  loss (SPSA, MeZO, EGGROLL).
- **Activation (node) perturbation**: perturb hidden activations,
  measure the induced loss change, and update weights to
  reproduce it (Dalm et al., arXiv:2310.00965, "activity-perturbed
  forward gradients" — two forward passes, no derivatives).
  Standard node perturbation historically needs 2–3 orders of
  magnitude more training cycles than backprop. DUST
  (`dust-no-backprop-pretraining`) is the current
  activation-perturbation method competitive at pretraining —
  because it perturbs activations independently at every token,
  making each token a virtual population member evaluated in one
  parallel forward pass.

## Why ZO was believed not to scale — and the current state

The classical case against ZO: lower bounds scaling with
dimension (Nemirovski & Yudin 1983; Duchi et al. 2015, as
characterized by MeZO), and dimension-dependent estimator
variance `O(d)·‖∇f‖²` (Liu et al., arXiv:2006.06224).

What exists now: competitive **fine-tuning** at 66B (MeZO) and
prompt-free fine-tuning at 7B (MeZO-SVRG); hyperscale-ES
pretraining only for a small int8 RNN at enormous population and
compute cost; and DUST, competitive with backprop at small token
budgets with the gap closing in population. **No fetched primary
source shows competitive frontier-scale Transformer pretraining
from scratch with ZO.** The Noise benchmark
(`noise-no-backprop-benchmark`) is the community's attempt to
close exactly this gap.

## Caveats

- Spall's 1992/1998 papers and the classical lower-bound primaries
  were not fetched (paywalled); their details are as cited by
  MeZO and follow-on work.
- EGGROLL is self-reported (2026) and not reproduced here.
- GPU-hour savings in MeZO are implementation-dependent (the
  paper's own warning).
