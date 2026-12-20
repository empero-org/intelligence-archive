# CIFAR-10 Benchmark — Airbench and the Origin of Muon

*Archive note: original synthesis for the Intelligence Archive,
2026-12-20. No upstream code is vendored; see `PROVENANCE.md`.*

## The benchmark

`KellerJordan/cifar10-airbench` is a speedrun-style benchmark for
CIFAR-10 classification: reach a target accuracy (94% or 96%) in the
fewest seconds on a single 400W NVIDIA A100 (`torch==2.4.1`).

Records as listed in the airbench README:

| Target | Time | FLOPs | Script |
|---|---|---|---|
| 94% | **2.59 s** (94.01%) | 0.29 PFLOPs | `airbench94_muon.py` |
| 96% | **27.3 s** (96.00%) | 3.1 PFLOPs | `airbench96_faster.py` |

⚠️ The airbench README itself notes these are no longer the fastest
known: hiverge's CIFAR-10 speedrun reports **94.02% in 1.98 s** on a
single A100 SXM4 80GB (PyTorch 2.4.0). The 96% record's current
global status was not verified.

## Why CIFAR-10 matters here: Muon's design was worked out on it

The modded-nanogpt README's provenance section attributes Muon's
experimental design choices to CIFAR-10 speedrunning, after Jeremy
Bernstein sent a draft of "Old Optimizer, New Norm" (arXiv:2409.20325):

1. **Nesterov momentum inside the update**, with orthogonalization
   applied *after* momentum.
2. A **quintic Newton–Schulz iteration** as the orthogonalization
   method, instead of an SVD.
3. **Non-convergent coefficients** (maximizing slope at zero) to
   minimize the number of Newton–Schulz iterations — the
   `(3.4445, -4.7750, 2.0315)` quintic, 3 steps in the CIFAR-10
   script.
4. Running the Newton–Schulz iteration in **bfloat16** (whereas
   Shampoo implementations often need fp32/fp64 inverse p-th roots).

The CIFAR-10 script `airbench94_muon.py` corroborates all four:
`zeropower_via_newtonschulz5` with those exact coefficients,
`steps=3`, bf16. The Muon optimizer that later cut the nanoGPT
speedrun from 31.4 to 24.9 minutes was born here, on a vision
benchmark with a 2.59-second record.

## What this folder is for

CIFAR-10 airbench is a good model of how optimizer research actually
happens: a tiny, fast, fixed benchmark where dozens of micro-decisions
can be tested in seconds, and where the winning ideas (orthogonalized
momentum updates) then transfer to language modeling. See
`muon-optimizer` for the optimizer itself and `optimizer-benchmark`
for the step-efficiency counterpart.

## Caveats

- Times/accuracies are upstream-reported; no run was reproduced.
- The 94.02% / 1.98 s hiverge claim is reported as hiverge's README
  claim; its logs were not audited.
