# Provenance — `nanogpt-speedrun-systems`

Verified against primary, openly available sources on **2026-12-20**.
Original synthesis; no upstream code copied.

| Claim area | Primary source | Pinned reference |
|---|---|---|
| Record-by-record systems changes (FP8, kernels, distributed Muon, CUDA graphs) | KellerJordan/modded-nanogpt `README.md` (technique list + world-record table) | Commit `4ea6b937337a4889b8cfe3f38a93d120048d8f71` |
| Current-record ablation table, sharded n-gram table, CUDA-graph capture | modded-nanogpt PR #360 | Merged 2026-09-28; merge commit `f9b6266f0b0aa3f4316b86394bce9304c84afdf8` |
| Run requirements (pinned `torch==2.10` cu128, patched FlashAttention-3 build, CUDA 13 runtime, ~7 min first-run compile latency) | modded-nanogpt `README.md`, "Running the current record" | Same commit |
| Timing/compile-flag rules | modded-nanogpt `README.md`, "Rules" + "Timing change after record 21" | Same commit |

Upstream license: MIT © 2024 Keller Jordan.

## Verification notes

- Record numbers, dates, and times transcribed from the upstream
  README table at the pinned commit (see
  `nanogpt-speedrun-record-history`).
- The ablation table is the PR author's estimate (mostly n=2, with a
  164 ms/millinat loss→time conversion); preserved with that caveat
  rather than presented as measured fact.
- No training was run for this archive; hardware-specific claims are
  reported as upstream's.
