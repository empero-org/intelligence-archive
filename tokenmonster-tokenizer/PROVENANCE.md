# Provenance — `tokenmonster-tokenizer`

Verified against primary, openly available sources on **2026-12-20**.
Original synthesis; no upstream code copied.

| Claim area | Primary source | Pinned reference |
|---|---|---|
| Run statistics (8 logs, mean 2.774 min, mean loss 3.2779, 1,393 iters, 8× H100) | alexjc/nanogpt-speedrun `records/200125_TokenMonster/` | Commit `5212caca3b5f` (2025-01-20) |
| Tokenizer equivalence (vocab 28,416, `val_ratio = 0.99011`, `val_tokens = 10485760`) | alexjc/nanogpt-speedrun training code | Commit `5212caca3b5f` |
| Vocabulary pin (`english-28416-balanced-v1`, SHA-256) | alexjc/nanogpt-speedrun | Commit `e512cce6bbf9` |
| Why outside the rules (fixed token streams) | KellerJordan/modded-nanogpt `README.md`, Rules + "Notable attempts & forks" | Commit `4ea6b937337a4889b8cfe3f38a93d120048d8f71` |

## Verification notes

- All 8 run logs were re-read; min/max/mean computed from their
  final lines.
- Bytes-per-token equivalence is asserted from the code constant
  and upstream description, not independently measured.
