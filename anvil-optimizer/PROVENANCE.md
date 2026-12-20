# Provenance — `anvil-optimizer`

Verified against primary, openly available sources on **2026-12-20**.
Original synthesis; no upstream code copied. Code-level claims were
checked against the shipped code at merge commit `f9b6266` (PR #360).

| Claim area | Primary source | Pinned reference |
|---|---|---|
| Record statistics (39.914 ± 0.120 s; 3.27731 ± 0.00099; n=18; p=9.4e-10) and ablation | modded-nanogpt PR #360 + record README (`records/track_1_short/2026-08-30_ANVIL2/`) | Merge `f9b6266f0b0aa3f4316b86394bce9304c84afdf8`; head `4f5270e5753b432a10d012bef3b2c4ca2d933707` |
| ANVIL mechanics (twin-rail schedule, 6-map cascade, lane equalizer, slow-rail-gated cautious decay, ships) | `train_gpt.py` at `f9b6266` (read-only inspection) | Merge commit above |
| Sampled softmax / hashed n-gram table implementation | `train_gpt.py`, `triton_kernels.py` at `f9b6266` | Merge commit above |
| Polar Express / NorMuon lineage | arXiv:2505.16932; arXiv:2510.05491 | Cited in code docstrings |

## Verification notes

- The "#92" record number appears in the upstream README table,
  not in PR #360's body or record docs; treated as the speedrun
  index, not a fact established by the PR itself.
- Maps' derivation/envelope claims and the "decay ×1.5" phrasing
  are README-only (not found in shipped code).
- One of 18 certification legs is ledger-only (raw log lost).
- No standalone ANVIL paper/repo found in searched sources.
- Upstream license: MIT © 2024 Keller Jordan.
