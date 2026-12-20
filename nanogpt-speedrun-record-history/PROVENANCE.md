# Provenance — `nanogpt-speedrun-record-history`

Verified against primary, openly available sources on **2026-12-20**.
The prose in `README.md` is original; `records.csv` is a mechanical
transcription of the upstream table (values, dates, descriptions,
contributors, and links copied from the source table, not re-typed by
hand — generated with a small parsing script from the pinned README).

## Sources

| Artifact | Primary source | Pinned reference |
|---|---|---|
| World-record table (all 94 rows) | KellerJordan/modded-nanogpt `README.md`, "World record history" | Commit `4ea6b937337a4889b8cfe3f38a93d120048d8f71` (2026-09-28) |
| Record #92 statistics and ablation | modded-nanogpt PR #360 | Merged 2026-09-28; merge commit `f9b6266f0b0aa3f4316b86394bce9304c84afdf8`; head `4f5270e5753b432a10d012bef3b2c4ca2d933707` |
| Record #92 logs / record README | `records/track_1_short/2026-08-30_ANVIL2/` upstream | Same commit |
| Track 2 table (record #18, 17.35 min) | modded-nanogpt `README.md`, "Speedrun track 2: GPT-2 Medium" | Same commit |
| Out-of-rules runs (TokenMonster, test-time training) | modded-nanogpt `README.md`, "Notable attempts & forks" | Same commit |

Upstream license: MIT © 2024 Keller Jordan.

## Verification notes

- Row counts: the upstream table has 92 numbered records; rows 94 in
  `records.csv` because record #21 appears three times (original +
  two re-timings under changed timing rules / newer PyTorch).
- Times are as reported upstream; no training was run for this archive
  and no record was independently reproduced. The current record's
  statistics were cross-checked against PR #360's body (18 runs,
  39.914 ± 0.120 s, 3.27731 ± 0.00099, p = 9.4e-10).
- The PR author discloses that one leg's raw logs were lost; that
  disclosure is preserved in the README above.
- `records.csv` preserves upstream `Log` cell text verbatim (relative
  paths under `records/` resolve against the upstream repository at the
  pinned commit) and extracts all `http(s)` links from each row into
  the `external_links` column.
- A second, log-level verification pass (read-only clone, 2026-12-20)
  spot-checked 14 records against their run logs; results are in the
  "Log-verified values" table in `README.md`. Discrepancies found:
  record #90's README-table time (1.13 min) vs. its record README /
  merge commit (1.1682 min measured); record #3 has no log upstream;
  records #1–#2 wall times are README-only. README dates are
  record/PR dates; several merge commits land weeks later.
