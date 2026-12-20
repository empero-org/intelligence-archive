# Provenance — `test-time-training`

Verified against primary, openly available sources on **2026-12-20**.
Original synthesis; no upstream code copied.

| Claim area | Primary source | Pinned reference |
|---|---|---|
| Mechanism (512-token chunks, loss before update, Adam-only step, per-sequence reset), claimed stats | modded-nanogpt PR #205 | Head `ca88efc0ce0eab35311dbd3fa42c9194429d94ba`; created 2026-01-23, closed unmerged 2026-01-29 |
| Rejection rationale (untimed backward passes, cost, credibility) | PR #205 discussion + modded-nanogpt `README.md` "Notable attempts & forks" | Commit `4ea6b937337a4889b8cfe3f38a93d120048d8f71` |
