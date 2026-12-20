# ANVIL — Averaged, Normalized Velocity with Isotropic Lanes

*Archive note: original synthesis for the Intelligence Archive,
2026-12-20. No upstream code is vendored; see `PROVENANCE.md`.*
*ANVIL is documented here only through its speedrun lineage
(PR #349 → #360); no standalone paper or repository was found.*

## Where ANVIL appears

ANVIL is the optimizer stack behind the nanoGPT speedrun's current
record (PR #360, merged 2026-09-28): **39.914 ± 0.120 s** (n=18
cold-cache runs), final validation loss **3.27731 ± 0.00099**
(p = 9.4e-10 against the 3.28 gate), versus record #89's
73.889 ± 0.137 s on the same interleaved session (−33.98 s, −46%).
One of the 18 legs lost its raw log to pod expiry; its numbers come
from the run ledger, witnessed by two independent pulls.

## What ANVIL is (verified against the shipped code)

ANVIL applies only to three sharded parameter banks — `qk_bank`,
`vo_bank`, and `mlp_bank`. Everything else (embeddings, `lm_head`,
value embeddings, the bigram table, scalars) uses Adam. Defaults:
`lr=0.023`, `weight_decay=2.25`, `beta2=0.9`.

1. **Twin-rail momentum.** One fp32 velocity state per bank, split
   into a fast rail and a slow rail (slow beta fixed at 0.98).
   Before step 514 the fast rail follows a scheduled beta
   (0.85 → 0.93 plateau → 0.85) and the blend is pure fast; from
   step 514 the fast beta freezes at 0.85 and the rails blend with
   weight 0.4385. A Nesterov lookahead then mixes the blended
   velocity with the current gradient.
2. **Re-derived orthogonalization maps.** A 6-tuple quintic
   cascade (Newton–Schulz family, bf16) with coefficients
   re-derived rather than taken from Polar Express
   (arXiv:2505.16932). The claimed envelope/tail-gain figures and
   the derivation method are README-only — not present in the
   shipped code.
3. **Lane-energy equalizer.** An EMA (beta2 = 0.9) of per-lane
   mean-squared update rescales each lane to equal RMS at constant
   Frobenius norm — the "isotropic lanes" part, described in code
   as following NorMuon's low-rank variance estimator
   (arXiv:2510.05491).
4. **Cautious decay gated on the slow rail.** Weight decay applies
   only where the *slow-rail velocity* agrees in sign with the
   current weight. Weights are stored as bf16 with a uint16
   mantissa sidecar and an fp32 "shadow" for exact updates.
5. **Terminal "ships".** Tail-EMA and blend readouts for the banks
   and embedding/head, applied on the clock at the final step,
   followed by decontraction renormalizations. One CUDA graph per
   ANVIL bank.

## ANVIL vs. Muon / NorMuon

| | Muon | NorMuon | ANVIL |
|---|---|---|---|
| Momentum | SGD momentum | + variance correction | Twin-rail EMA velocity + Nesterov blend |
| Orthogonalization | Newton–Schulz / Polar Express | same family | 6-map re-derived quintic cascade |
| Per-lane scaling | none | low-rank variance estimator | lane-energy EMA equalizer |
| Weight decay | standard | — | sign-aligned (cautious), gated on slow rail |
| Precision | bf16 | — | fp32 shadow + uint16 mantissa sidecar |

## The honest ablation

The record's ablation (26 removal legs interleaved with 7 champion
anchors, mostly n=2) attributes +5.08 s to ANVIL — but split it:

- Update rule vs. record #89's Muon: **−0.47 s wall, +4.9
  millinats → net +0.33 s.** Nearly wall-neutral.
- Ships/anneal endgame: **+0.52 s wall, +20.2 millinats → +3.82 s.**

Most of the ANVIL gain is the terminal readout, not the update
rule. The ablation's val-loss deltas are priced with an exchange
rate (164 ms/millinat) *chosen so the table sums to 33.98 s*
(measured band 120–250), so per-row nets are model-dependent.

## Companion mechanisms in the same record

- **Sampled softmax** (training only; validation stays full-vocab):
  a shared candidate set of all batch targets plus stride-drawn
  negatives, shrinking from 10,240 candidates to full softmax at
  step 1107 of 1,194. Largest single ablation item: +8.40 s.
- **Hashed n-gram table**: 84,602,880 rows × 768 dim (65.0B logical
  parameters, 224× record #89), bigram and trigram channels sharing
  one table through an 8,192-row ±1 sign pool; only touched rows
  are pulled, gradient-communicated, and Adam-updated.

## Caveats

- The ANVIL maps' derivation/envelope claims are unverified
  (README-only). The incumbent #89 Muon was not diffed
  side-by-side in this pass.
- ANVIL is inseparable from its record's shipping endgame; do not
  cite "+5.08 s for ANVIL" without the split above.
- No external paper or repository for ANVIL was found in searched
  sources (flagged as not-found, not proven non-existent).
