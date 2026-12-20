# Provenance — `cifar10-benchmark`

Verified against primary, openly available sources on **2026-12-20**.
Original synthesis; no upstream code copied.

| Claim area | Primary source | Pinned reference |
|---|---|---|
| Airbench records (94.01% in 2.59 s; 96.00% in 27.3 s; single 400W A100, torch 2.4.1) | KellerJordan/cifar10-airbench `README.md` | <https://github.com/KellerJordan/cifar10-airbench> (MIT) |
| Muon design choices worked out on CIFAR-10 (Nesterov-before-orthogonalization, quintic Newton–Schulz, non-convergent coefficients, bf16) | KellerJordan/modded-nanogpt `README.md`, "Provenance" | Commit `4ea6b937337a4889b8cfe3f38a93d120048d8f71` |
| Code corroboration (coefficients, steps=3, bf16) | `airbench94_muon.py` | <https://github.com/KellerJordan/cifar10-airbench/blob/master/airbench94_muon.py> |
| Faster 94% claim (94.02% in 1.98 s) | hiverge/cifar10-speedrun `README.md` | <https://github.com/hiverge/cifar10-speedrun> (linked from airbench README) |
