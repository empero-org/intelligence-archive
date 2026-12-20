# Provenance — `optimizer-benchmark`

Verified against primary, openly available sources on **2026-12-20**.
Original synthesis; no upstream code copied. All claims checked
against a read-only clone at HEAD
`4ea6b937337a4889b8cfe3f38a93d120048d8f71` (2026-09-28), plus
GitHub API metadata for the record PR.

| Claim area | Primary source | Pinned reference |
|---|---|---|
| Track definition, validity conditions, statistical rule, fixed baseline (batch/arch/data) | `records/track_3_optimization/README.md` + `train_gpt_simple.py` | Commit `4ea6b93…` |
| Record #46 (2,690 steps, 3.278329 mean val_ema, n=8) | `records/track_3_optimization/results/20260619_cwd_rowfloor_tailema/` (8 logs + record README), PR #328 | Merge `aa72e21ceaa40f583af6df4b03593628e7d84777`; head `a855e31119d7085f8478237942a442c999e29f73` |
| Progression table | `records/track_3_optimization/README.md`, "Notable results history" | Commit `4ea6b93…` |
| SOAP-Muon stack description | Track-3 README "Active techniques in current record" + record #46 README | Commit `4ea6b93…` |

## Verification notes

- Record #46 statistics were independently recomputed from the 8
  shipped logs (mean 3.27832875 at step 2,690; rule threshold
  passes at 2,690, fails at 2,685).
- Tail-EMA readout nuance (raw crossing 2,735 steps) verified
  from the same logs.
- External papers cited in upstream tables (Muon, NorMuon, SOAP,
  MuLoCo, Aurora, Cautious WD) were not re-audited; they are
  cited here only as upstream attributions.
- Upstream license: MIT © 2024 Keller Jordan.
