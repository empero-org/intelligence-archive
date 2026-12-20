# NanoGPT Speedrun — Architecture Techniques

*Archive note: original synthesis for the Intelligence Archive,
2026-12-20. No upstream code is vendored; see `PROVENANCE.md`. Every
technique below is documented in the upstream world-record table or
README at the pinned commit; where a technique comes from a paper,
the paper is linked.*

The speedrun's model is no longer nanoGPT's model. It is a heavily
modified Transformer whose architecture choices were each justified by
a measurable record improvement. This folder groups the
*architecture-level* changes (as opposed to optimizer and systems
changes, covered in `muon-optimizer` and `nanogpt-speedrun-systems`).

## The modernized core (records #2, #5)

- **Rotary position embeddings (RoPE)** — replaces learned absolute
  position embeddings; record #2 (2024-06-06) combined tuned LR with
  RoPE to cut 45 → 31.4 minutes. Original paper: Su et al.,
  "RoFormer", arXiv:2104.09864.
- **QK-norm** — normalizing queries and keys before the attention
  dot-product, stabilizing training at higher learning rates; first
  appears in record #5 (2024-10-14).
- **ReLU² MLP activation** — squared ReLU instead of GELU, in the
  same record #5 bundle, along with padded embeddings and zero-init
  projections (a muP-like initialization trick).
- **Zero-init projections** — output projections initialized to zero
  so blocks start as near-identity maps.

## Attention structure

- **Long-short sliding-window attention (Gemma 2 style)** — alternating
  long and short attention windows; record #12 (2024-11-19) replaced
  1024-context dense causal attention with 64K-context FlexAttention
  (5.03 min), and record #20 (2025-01-16) introduced the long-short
  pattern. Gemma 2 paper: arXiv:2408.00118.
- **Window-size warmup / YaRN** — attention window grows during
  training (record #13, 2024-11-24; YaRN incorporated dynamically in
  record #31, 2025-09-10).
- **Flash Attention 3** — record #29 (2025-09-03).
- **Value embeddings** — extra per-position embeddings mixed into
  attention values, inspired by Zhou et al., "Value Residual
  Learning" (arXiv:2410.17897); record #14 (2024-12-04), with U-net
  and split variants in records #15–#17.
- **Sparse attention gate** (record #28, 2025-08-23); **paired-head
  attention** (record #58, 2026-01-07); **learnable XSA** (record
  #82, 2026-04-29); **mixed-width QK attention** in the current
  record (#92, 64-dim QK on most layers, half-width V on two layers).

## Residual-stream tricks

- **Skip connections from the embedding into every block** (record #9,
  2024-11-06) and U-net-pattern skips (record #11).
- **Value and embedding "skip" connections + logit softcap** in
  record #9; softcap later lowered from 30 to 15 (record #18,
  2025-01-04).
- **Backout** — reusing earlier-layer activations for the final
  layers (record #40, 2025-10-04; Track 2 record #15).
- **Smear module** — token embeddings smeared one position forward
  (record #34, 2025-09-18).
- **MUDD skip connections** — record #81 (2026-04-22), refined with
  gates and "lightweight dynamically composable MHA" in record #85
  (2026-05-27).
- **Partitioned hyperconnections** (record #73, 2026-02-12), later
  replaced by a single saved activation (record #77, 2026-03-06).

## Heads, embeddings, and the output layer

- **Untie embedding and `lm_head`** (record #8, 2024-11-03); later
  re-tied and re-tuned with FP8 scales (record #51, 2025-12-19), then
  untied again at 2/3 of training in the multi-token-prediction
  record (#53, 2025-12-22).
- **Hashed bigram embeddings** (record #62, 2026-01-19), grown to an
  84.6M-row hashed n-gram table with sign trick in the current
  record (#92) — 65B parameters in the table, sharded across GPUs
  with sparse row-wise updates.
- **Multi-token prediction** (record #53) and **prefix-token
  prediction auxiliary loss** (record #88, 2026-07-13).
- **FP8 `lm_head` with offset logits and asymmetric rescale**
  (records #19, #54).

## What to read first

The upstream README's technique list (pinned commit) is the
authoritative index; each record row links a run log that embeds the
full source of that version. For the ideas' origins: RoFormer
(2104.09864), Gemma 2 (2408.00118), Value Residual Learning
(2410.17897), NorMuon (2510.05491, optimizer side).

## Caveats

- Attribution of a *specific* record's gain to a *specific* technique
  is only as clean as the upstream row description; many records
  bundle several changes. This folder preserves those bundle
  descriptions rather than inventing isolated effect sizes.
- Several techniques (logit softcap, smear, hashed n-grams) impose
  structure unlikely to transfer to frontier-scale training; the
  upstream FAQ makes this point itself.
- **Negative results (checked, do not claim):** no token healing, no
  in-repo deduplication, and no data-quality curriculum exist in the
  upstream `data/` or `track_1_short/` code — data gains are
  pipeline/schedule gains only (EoS-aligned batches, document-length
  caps, sequence/window/batch schedules). QK-norm's origin paper was
  not verified; its evidence is record #5's log and code attribution.
  The Gemma 2 attribution for logit softcapping comes from code
  comments, not a verified passage in the paper.
