# Provenance — `gpt2-medium-benchmark`

Verified against primary, openly available sources on **2026-12-20**.
Original synthesis; no upstream code copied. A log-level audit of
every record was performed against a read-only clone at HEAD
`4ea6b937337a4889b8cfe3f38a93d120048d8f71`.

| Claim area | Primary source | Pinned reference |
|---|---|---|
| Track 2 table (18 records), rules exception for `coordinate_descent_tuning` | KellerJordan/modded-nanogpt `README.md`, "Speedrun track 2: GPT-2 Medium" | Commit `4ea6b93…` |
| Record #18 (17.35 min, two logs 2.9165/2.9166, 4,740 steps) | `records/track_2_medium/2025-12-31_BulkSmallTrackTransfer/`, PR #188 | Merge `d7011639…`, head `3b1ab58b…` |
| Snoo (#12), EMA wrapper (#13), combination (#14) | PRs #128, #129, #137 + record READMEs | PR #128 head `7aae0969…`; #129 head `16a66905…`; #137 head `1f5d3d78…` |
| Backout (#15), Smear-MTP (#16) | PRs #139, #151 | PR #139 head `bcbc2622…`; #151 head `f3214b91…` |
| Value embeddings (#9), second input embedding (#10) | PRs #119, #124 | PR #119 head `3fe7e76b…`; #124 head `34f5696a…` |

## Audit findings (discrepancies preserved, not smoothed over)

- #17 committed log: 24.93 min / 5,960 steps (pre-#9 config);
  22.98 min table time unverified.
- #9–#14: table times differ from both committed logs and
  multi-run means in record READMEs.
- #11: no log/directory/date/contributor (ghost row).
- #1: no wall-clock or val loss in `main.log`; time rests on the
  external `llm.c` discussion #481.
- Table dates are run/PR-creation dates; PRs #119–#157 were merged
  in bulk 2025-12-02 → 2026-01-01.
- Upstream license: MIT © 2024 Keller Jordan.
