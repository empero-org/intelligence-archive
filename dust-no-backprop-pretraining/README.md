# DUST — Pretraining Transformers Without Backpropagation

*Archive note: original synthesis for the Intelligence Archive,
2026-12-20. No upstream code is vendored; see `PROVENANCE.md`.*

## The claim

DUST (Dahal, Mandal, Gülbahar & Vegesna, Q Labs, October 2026) is
presented as the first **zeroth-order method competitive with
backprop at pretraining transformer language models**. It trains a
transformer using only forward evaluations and SGD — no backward
pass, no autograd.

## How it works

DUST perturbs **activations** (node perturbation), independently at
every token, so each token is a virtual population member and a
single forward pass evaluates the whole population in parallel.
This is the key difference from weight-space evolution strategies
(ES), which perturb parameters and need one forward pass per
candidate. Credit assignment then converts the population's loss
differences into per-layer update signals, with interference and
tuning handled explicitly (paper §2.2–2.3).

## Results (from the paper, verified from the published text)

- **Beats backprop at small budgets**: at 100k and 1M tokens, DUST
  ends below tuned backprop — from a few hundred draws at 100k and
  from a thousand draws at 1M.
- **Gap closes with population**: at 10M and 20M tokens the gap to
  backprop shrinks as population grows (64 → 256 → 1k → 4k → 16k).
  At 10M the fitted limit lands just above backprop; at 20M the
  ladder is still falling at 16k draws, with a power-law fit putting
  the limit at 4.431 (95% interval 3.89–4.58) below backprop's 4.633
  — read by the authors as evidence the gap keeps closing, not as a
  measured limit.
- **Orders of magnitude more efficient than weight-space ES**:
  EGGROLL (the state-of-the-art ES baseline, low-rank weight
  perturbations) at 16k population still does not reach DUST at 64
  draws; continuing EGGROLL's ladder puts matching DUST's smallest
  population at several thousand to ~10⁴× that population. The
  paper states DUST is on the order of 10³–10⁴× more efficient than
  a transformer implementation of EGGROLL from 1M tokens up.
- **Larger models are more population-efficient, not less**: a
  243M-parameter model outperforms a 120× smaller model at most
  population sizes — contrary to the standard belief that
  zeroth-order methods don't scale.
- **Gradient estimates align with backprop's** as population grows,
  and stay well aligned at every tested scale (up to 1B tokens).

## The minimal implementation

`qlabs-eng/dust` (MIT) is a minimal implementation preserving the
paper's estimator and tuned defaults, omitting execution
optimizations from the full experiments:

- Model: 8-layer, 512-wide transformer, sequence length 2,048,
  batch size 8.
- Data: FineWeb, 1M and 10M training budgets (plus shared val/test
  splits of 544 sequences each), fixed BPE-4096 tokenizer.
- Populations: **256, 1024, 4096, 16384**, using respectively 1, 1,
  4, and 8 GPUs; the default is 16,384 on eight GPUs. Each population
  selects tuned per-layer draw allocation, credit decay, and
  optimizer settings.
- A backprop SGD baseline on the same model and data is included
  for comparison.

## Why it matters

Backprop has co-evolved with architectures, optimizers, and
hardware, and requires differentiability. A forward-only method
that is competitive at pretraining — especially one whose
efficiency *improves* with model size — suggests compute-rich,
search-based credit assignment could eventually surpass backprop.
The Noise benchmark (`noise-no-backprop-benchmark`) was built to
push exactly this direction.

## Caveats

- All numbers above are the paper's reported results; no training
  was run for this archive, and the paper's full result tables were
  not independently re-audited (figure-level values were read from
  the published HTML).
- "Competitive with backprop" is regime-dependent: DUST under SGD
  rivals backprop under SGD, but the paper and the Noise README
  both note it still trailed backprop under Adam at publication.
- The EGGROLL efficiency factor (10³–10⁴×) is an extrapolation from
  fitted ladders, flagged as such in the paper.
