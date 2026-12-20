# Provenance — `dust-no-backprop-pretraining`

Verified against primary, openly available sources on **2026-12-20**.
Original synthesis; no upstream code copied.

| Claim area | Primary source | Pinned reference |
|---|---|---|
| DUST method (activation/node perturbation, per-token virtual population), results vs backprop and EGGROLL, scaling findings | Dahal, Mandal, Gülbahar & Vegesna, "Dust: Pretraining Transformers Without Backpropagation", Q Labs, Oct 2026 | <https://qlabs.sh/research/dust> (published HTML; text extracted and checked 2026-12-20) |
| Minimal implementation: 8-layer/512-wide model, seq 2048, batch 8, populations 256/1024/4096/16384, 1M/10M FineWeb budgets, BPE-4096 | qlabs-eng/dust `README.md` | <https://github.com/qlabs-eng/dust> (MIT, per repo API) |
| EGGROLL baseline identity (low-rank evolution strategies) | Sarkar et al., "Evolution Strategies at the Hyperscale", arXiv:2511.16652 | <https://arxiv.org/abs/2511.16652> (title/ID verified) |

## Verification notes

- Results quoted are from the paper's TL;DR and §3.2 text as
  published; figure-level numbers (e.g. the 20M-token fitted limit
  4.431 vs backprop 4.633) are the paper's own figures.
- Upstream license: MIT (repo).
