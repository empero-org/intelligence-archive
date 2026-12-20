# Provenance — `nanogpt-speedrun-architecture`

Verified against primary, openly available sources on **2026-12-20**.
Original synthesis; no upstream code copied.

| Claim area | Primary source | Pinned reference |
|---|---|---|
| Technique list and per-record descriptions | KellerJordan/modded-nanogpt `README.md` (technique list + world-record table) | Commit `4ea6b937337a4889b8cfe3f38a93d120048d8f71` |
| RoPE | Su et al., "RoFormer: Enhanced Transformer with Rotary Position Embedding", arXiv:2104.09864 | <https://arxiv.org/abs/2104.09864> (ID + title verified via arXiv API) |
| Long-short sliding windows | Team, Gemma, et al., "Gemma 2", arXiv:2408.00118 | <https://arxiv.org/abs/2408.00118> (verified via arXiv API) |
| Value embeddings | Zhou et al., "Value Residual Learning", arXiv:2410.17897 | <https://arxiv.org/abs/2410.17897> (verified via arXiv API; cited in upstream README ref. 8) |
| NorMuon (optimizer-side, mentioned for context) | arXiv:2510.05491 | <https://arxiv.org/abs/2510.05491> (verified via arXiv API) |
| Current record's architecture (mixed-width QK, hashed n-gram table) | modded-nanogpt PR #360 | Merged 2026-09-28; merge commit `f9b6266f0b0aa3f4316b86394bce9304c84afdf8` |

Upstream license: MIT © 2024 Keller Jordan.

## Verification notes

- Record numbers/dates/times above are transcribed from the upstream
  README table at the pinned commit (see `nanogpt-speedrun-record-history`).
- arXiv IDs were checked against the arXiv API on 2026-12-20; paper
  contents were not re-audited — citations here mark *origins*, not
  endorsements of every claim in those papers.
- Where the upstream table bundles several changes into one record,
  this folder preserves the bundle instead of attributing an isolated
  effect size.
