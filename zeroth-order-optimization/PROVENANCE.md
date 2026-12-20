# Provenance — `zeroth-order-optimization`

Verified against primary, openly available sources on **2026-12-20**.
Original synthesis; no upstream code copied.

| Claim area | Primary source | Pinned reference |
|---|---|---|
| SPSA two-evaluation estimator, Bernoulli vs Gaussian perturbations | Li, Xia & Xu, arXiv:2203.03075; Cao, arXiv:1405.0769 (as verified in report) | arXiv (open access) |
| SPSA origin | Spall (1992), IEEE Trans. Automat. Control 37(3):332–341 | Bibliographic details via MeZO ref [88]; full text paywalled, not fetched |
| MeZO (in-place ZO-SGD, memory claims, fine-tuning scope) | Malladi et al., arXiv:2305.17333 | <https://arxiv.org/abs/2305.17333> |
| MeZO-SVRG (control variates, prompt-free fine-tuning) | Gautam et al., arXiv:2404.08080 | <https://arxiv.org/abs/2404.08080> |
| EGGROLL (rank-r perturbations, hyperscale ES, GRU pretraining result) | Sarkar et al., arXiv:2511.16652 | <https://arxiv.org/abs/2511.16652> |
| Activation/node perturbation (activity-perturbed forward gradients) | Dalm et al., arXiv:2310.00965 | <https://arxiv.org/abs/2310.00965> |
| ZO variance / dimension dependence | Liu et al., arXiv:2006.06224 | <https://arxiv.org/abs/2006.06224> |

## Verification notes

- MeZO and MeZO-SVRG claims are the papers' reported results;
  no experiments were run for this archive.
- EGGROLL (2026) is self-reported and not reproduced.
- Classical lower-bound primaries (Nemirovski & Yudin 1983;
  Duchi et al. 2015) were not fetched; cited as characterized by
  MeZO.
- Repos: `princeton-nlp/MeZO`, `amazon-science/mezo_svrg`
  (Apache-2.0, per repo API).
