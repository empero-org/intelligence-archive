# Block Recurrent Full-Bandwidth Transformer (Block FBT)

*Original synthesis for the Intelligence Archive, 2026-12-24. No upstream code, weights, datasets, or model artifacts are vendored. Every quantitative result below is a report from the cited alphaXiv preprint (v2, submitted 23 December 2026), not an independent reproduction. The paper is an alphaXiv exclusive and was not yet on arXiv at retrieval time. See [PROVENANCE.md](PROVENANCE.md) for the source pin, license status, and verification limits.*

Block Recurrent Full-Bandwidth Transformer (Block FBT) extends the full-bandwidth transformer (FBT) family covered in [latent feedback for language models](../latent-feedback/README.md). FBT feeds each position's top-layer hidden state into the next position, which improves generation quality but makes token scoring sequential and breaks standard speculative decoding. Block FBT keeps latent recurrence between blocks while removing it within each block, so one forward pass can verify a block of drafts exactly. This note summarizes the mechanism, training and evaluation setup, reported accuracy and speed, drafter dependence, and limits. It does not re-derive FBT; see the [latent-feedback](../latent-feedback/README.md) note for the recurrence, the multi-pass training recipe, and the pipelined-correction alternative (Feedback Shortcut). General speculative-decoding background is in [inference systems](../inference-systems/README.md), and looped or recurrent transformer context is in [looped transformers](../looped-transformers/README.md).

## 1. The problem and the proposed fix

FBT's recurrence is

```text
h_t^L = f_theta(e_t ⊗ h_(t-1)^L; C)
```

where `e_t` is the embedding of the token decoded from the preceding top state, `C` is the preceding context/KV cache, and the fusion is a gated linear unit (see [latent feedback](../latent-feedback/README.md)). Standard speculative decoding drafts several tokens and verifies them in one parallel forward pass. With FBT, a drafted position needs the preceding position's top-layer state, which is only computed sequentially, so a parallel verification pass does not have the true state for every drafted position. Existing work either uses a stand-in or adds a correction pass: *Feedback Shortcut* (arXiv:2611.28227v1) trains a projection from multi-token-prediction head states to stand-ins and adds a pipelined correction pass inside verification, at extra compute per token.

Block FBT changes the model instead of the verification procedure:

- Partition the sequence into consecutive blocks.
- Each position in a block reads the final hidden states of **all tokens before the block** through learned cross-attention. Positions within a block do not pass their new latents to one another.
- Latent recurrence therefore holds between blocks but not within a block. One forward pass scores a candidate block; the accepted prefix becomes the actual block, and later blocks read its latents.
- Under serial decoding, blocks have size one, and the model keeps the per-position recurrence. Under speculative decoding, the drafter's accepted drafts set the block boundaries dynamically.

Because accepted drafts determine block boundaries, and block boundaries determine which latents later tokens read, the distribution Block FBT samples from is **drafter-dependent**. Standard speculative decoding samples exactly from the target distribution (for a fixed target model); Block FBT samples from a mixture over block layouts whose probabilities are decided by the drafter. The paper derives this distribution in its Appendix A and notes that teacher-forced scoring gives exact likelihoods for greedy drafts, while sampled drafts give bounds.

## 2. Name and relationship to prior work

- **Block-Recurrent Transformer (BRT)** (arXiv:2203.07852) also uses blocks and recurrence across blocks, but its goal is to compress long history into a fixed-size recurrent state for long-context efficiency. Block FBT keeps per-token latents in the KV cache and uses deep-to-shallow latent feedback for expressiveness, while making block verification exact. The goals and trade-offs differ; the similar name should not be read as the same method.
- **Block diffusion** language models (for example BD3-LMs) generate blocks in parallel with a block-causal mask and a different sampler. Block FBT is a deterministic verifier over candidate blocks produced by an external drafter; it is not a diffusion sampler.
- **Feedback Shortcut** (arXiv:2611.28227v1) keeps standard FBT and repairs drafts with MTP-head stand-ins and pipelined correction. Block FBT changes the architecture so blocks can be verified in one pass without a correction pass; the paper reports that predicted draft latents in the Feedback Shortcut style can compose with Block FBT, though the observed gains are mostly at 74M.
- **Related latent-feedback designs** (T²MLR, Latent Recurrent Transformer, Attention Latent Feedback, temporal residual) are covered in the [latent-feedback](../latent-feedback/README.md) note. Their recurrences are not interchangeable with FBT or Block FBT.

## 3. Training and evaluation setup

- **Models:** transformer, FBT, and Block FBT at 196M (10 layers) and 897M (20 layers); additional ablations at 74M (6 layers) and 126M (8 layers). Parameter counts exclude the FBT fusion parameters and the Block FBT latent-attention parameters (about 1%). Architecture and training code are adapted from nanochat (Karpathy, 2025), including value embeddings, smear, and backout. Neither FBT nor Block FBT applies cross-entropy loss on the first pass without latents. The FBT baseline uses additive gate fusion following ByteDance Seed (2026), with `W_H` zero-initialized.
- **Pretraining:** ClimbMix data with the nanochat recipe, sequence length 2048, 100 tokens per scaling parameter (7.0B tokens at 196M, 43.5B at 897M), Muon for weight matrices and AdamW for the rest, with the learning rate linearly decayed to 5% over the last 65% of training. Multi-pass training starts at 66% of iterations (2 passes for 28% of iterations, 3 passes for the last 6%). Prefix mixin has mean half of each document and jitter `±0.02`. Block FBT is trained on random blocks with `p ~ U(0, 1/2)` per document.
- **Supervised fine-tuning:** OpenMathInstruct-2, 5M-solution split, one epoch, 2.26B tokens, 4379 steps, learning rate 0.2 times pretraining, 3% warmup, linear decay to zero over the second half. A held-out set of 4096 conversations (4085 problems) is used, with other solutions to those problems removed from training. Loss is on solution tokens. FBT and Block FBT train with 3 passes and the prompt as one block; Block FBT uses random blocks of at most 5 tokens.
- **Drafter:** four MTP heads in DeepSeek-V3 style, one transformer block per head, initialized to identity, fit with Soft-MTP (Teoh, 2026) on the training data for 3000 steps at 196M and 12000 steps at 897M, with model weights frozen. Speculative decoding uses four greedy drafts per round and keeps them up to the first that differs from the model's greedy token. The drafter-agnostic experiments also use EAGLE-3, DFlash 2, a 196M transformer (OpenMath or web-only), and Qwen3.5-0.8B.
- **Evaluation:** GSM8K, MATH-500, and held-out OpenMathInstruct-2 problems, greedy decoding up to 1024 tokens, Pass@1; cross-entropy loss on the first 512 held-out solutions in bits per byte. The standard error of accuracy is at most 2.1 points. Efficiency is reported as tokens per forward (mean accepted drafts plus one) and compute per token, `(gamma + 1) / (mean accepted + 1)`. Throughput is measured on one H100 using GPU kernel time only, batch sizes 1 to 512, timed on GSM8K prompts until the first sequence in the batch reaches 128 tokens.

## 4. Reported accuracy

Table 1 of the paper reports greedy Pass@1 on the three evaluation sets (percent). "Speculative" means up to four greedy drafts with no correction pass.

| Size | Method and decoding | GSM8K | OpenMath | MATH-500 |
|---|---|---:|---:|---:|
| 196M | Transformer, serial | 26.1 | 44.0 | 19.6 |
| 196M | FBT, serial | 29.0 | 51.0 | 24.8 |
| 196M | FBT + pipelined correction | 29.6 | 50.5 | 20.4 |
| 196M | Block FBT, serial | 30.2 | 48.9 | 23.4 |
| 196M | FBT, speculative | 21.8 | 37.6 | 12.6 |
| 196M | Block FBT, speculative | 28.8 | 49.4 | 18.6 |
| 897M | Transformer, serial | 48.7 | 71.1 | 29.4 |
| 897M | FBT, serial | 50.0 | 72.4 | 34.8 |
| 897M | FBT + pipelined correction | 50.0 | 74.7 | 34.0 |
| 897M | Block FBT, serial | 50.4 | 73.2 | 34.0 |
| 897M | FBT, speculative | 46.8 | 67.4 | 28.0 |
| 897M | Block FBT, speculative | 48.2 | 71.9 | 31.8 |

The paper's summary of the table, as reported:

- Under serial decoding, Block FBT nearly matches standard FBT. At 196M it loses 1.9 points on average to serial FBT and retains 84% of FBT's gain over the transformer; at 897M it matches serial FBT in loss and accuracy (1.1e-3 bits per byte higher loss, 0.1 points higher accuracy).
- Under speculative decoding with four drafts, Block FBT loses 1.9 points on average at both sizes (0.6 points with two drafts). It remains the most accurate method on average, 2.4 points ahead of the transformer at 196M and 0.8 points ahead at 897M. The transformer is ahead by at most a point on MATH-500 at 196M and on GSM8K at 897M (48.7 versus 48.2).
- Uncorrected FBT under speculative decoding loses 3.2 to 13.4 points and falls below the transformer. Pipelined correction recovers most of FBT's accuracy, but raises compute per token to 2.0-2.1, versus 1.2-1.3 for speculative decoding alone.

## 5. Speed, compute, and batch-size behavior

- **Speed/accuracy trade-off at 897M:** Block FBT stays within a point of its serial accuracy at one or two drafts and loses at most 1.9 points at three or four drafts; FBT loses up to 5.0 points at the same tokens per forward. With two drafts, Block FBT decodes 1.6 to 2.3 times faster than serial; at batch sizes of 256 and above it is within 6% of four-draft speed. Four drafts raise Block FBT's loss by less than half of its lead over the transformer, while a single draft puts FBT behind the transformer.
- **Throughput on one H100 (GPU kernel time):** serial Block FBT is about 4-6% slower than the transformer; speculative Block FBT is within 4% of the transformer with four drafts and within 10% with fewer drafts. The latent attention adds about 2% FLOPs but one extra KV-cache layer (as large as each of the 20 layers), so the cost is cache-read bound. With four drafts, Block FBT without correction is 10-43% faster than FBT with pipelined correction at batch sizes of 16 and above, and about as fast at batch size 1. Over serial decoding, Block FBT speeds up 1.6 to 2.9 times with four drafts, about as much as the transformer (1.6 to 2.8 times).
- **Pipelined correction:** the correction pass adds 0.9 to 2.7 more positions per forward than speculative decoding alone at one to four drafts. FBT throughput falls to 1.05-1.10 times transformer serial at batch size 512 regardless of the number of drafts; Block FBT with two drafts at batch size 512 runs 1.54 times transformer serial, versus 1.51 with four drafts.
- **Drafter dependence:** with EAGLE-3, DFlash 2, Qwen3.5-0.8B, and other drafters, loss at the same tokens per forward is nearly the same, and greedy accuracy falls with the number of drafts at about the same rate for every drafter, by at most 2.7 points with up to seven drafts (paired standard error 0.6-0.8), versus 5.0 points for FBT with its own heads at four drafts. The exception is the web-only 196M transformer drafter, which reaches at most 2.7 tokens per forward and costs more loss from about two drafts onward because of uneven blocks.
- **Block layout:** on 512 held-out OpenMath solutions, the drafter's block layout had lower loss than random layouts with the same number of blocks per text, but its lead over smoothed random layouts is within noise at three and four drafts. The paper states that the realized layout matters but does not establish why the drafter's boundaries help. Long blocks form over predictable tokens (kept drafts), which need the latents least; rejected drafts (hard tokens) often get stale latents. On held-out OpenMath, kept drafts have median KL `1.4e-6` nats (nearly half below `1e-6`), versus `4.3e-4` nats for rejected drafts (about 300 times larger); 59% of rejected drafts are at the stalest position of a longer block, and the other 41% start their round (block size one).

## 6. Ablations

- **Latent query layer:** layer 2 is better than layer 1 or layer 3.
- **Latent attention:** attending over all earlier latents is better than reading only the last latent, their mean, a learned projection, or skipping `k` latents.
- **Training blocks:** random blocks beat fixed blocks; `p ~ U(0, 1/2)` is better than `U(0, 1)` or `U(0, 1/4)`.
- **Prefix mixin and jitter:** the paper reports ablation results for both.
- **Local window:** local attention over the last 64 latents retains 96-98% of the gain, and the last 16 retains 95%, without retraining. This suggests a fixed-size KV cache may suffice, though the paper leaves a full evaluation to future work.
- **Predicted draft latents:** Feedback Shortcut-style predicted latents can compose with Block FBT, with gains mostly at 74M.

## 7. What this does not establish

- **Scale and domain:** experiments go up to 897M parameters and evaluate math after OpenMathInstruct-2 fine-tuning. Larger models and other domains such as code or open-ended chat are untested.
- **Serial gap:** Block FBT is less expressive than FBT under speculative decoding by design. The paper notes that under serial decoding it could match FBT in principle, but trained on random blocks it does not yet; training on fewer drafts narrows the gap but makes long blocks costlier.
- **Architecture optimizations:** the latent attention has room for optimization. Local attention over the last 64 latents may suffice, and more layers before the latent query might help at larger scale (the paper mentions induction heads), but this is not ablated beyond a 10-layer 196M model.
- **Reinforcement learning:** Block FBT trains on random blocks, so it is robust to drafter block layouts. RL on speculatively decoded rollouts would train only on the drafter's blocks and might become reliant on them; the paper suggests varying `gamma`, using multiple draft models, or randomizing as mitigations.
- **Agentic rollouts:** a token stream that mixes model output with tool traces could let Block FBT read tool output as one block (one prefill instead of two or three passes), but whether this works for long blocks mid-rollout is future work.
- **Replication and variance:** no independent replication; one seed per run; paired seed noise on gaps is about 1-2e-4 bits per byte, and accuracy standard error is up to 2.1 points.
- **Release status:** alphaXiv exclusive at retrieval. The author's X thread (2026-12-23) says arXiv, code, and weights are coming later; no code or weights were inspected for this note.

## 8. Evaluation guidance

A Block FBT or latent-feedback speculative-decoding report should state:

1. **The exact recurrence and block rule:** which positions read which latents, how block boundaries are chosen at inference, and whether the likelihood is exact for the reported decoding path (greedy drafts, sampled drafts, or a bound).
2. **The drafter:** its architecture, number of draft heads, training objective (for example Soft-MTP), acceptance policy, and number of drafts. The served distribution is drafter-dependent, so results are not drafter-independent.
3. **The accuracy comparison:** serial versus speculative accuracy for each method, per task and with the average defined, alongside the standard-transformer baseline and the pipelined-correction alternative. A single average can hide task-specific reversals.
4. **The compute and speed basis:** tokens per forward, compute per token, GPU kernel time versus host-inclusive wall-clock, hardware, batch size, sequence length, and whether the drafter cost is included.
5. **The model scale and domain:** parameter count, training tokens per parameter, fine-tuning data, and whether the result holds outside math.
6. **The variance:** seeds and standard errors; the paper uses one seed per run and reports accuracy standard errors up to 2.1 points.
7. **The block layout:** how the drafter's blocks compare with random or fixed layouts at the same average block size, and whether the realized layout is within noise.

## 9. Limits and open questions

- Single alphaXiv preprint (v2, 23 December 2026), not peer-reviewed in this archive's record, with arXiv, code, and weights still pending at retrieval.
- The paper reports no independent replication; the archive has not run the models or checked the code.
- The 897M scale and math-only fine-tuning leave open whether the accuracy trade-off and speed gains hold at larger scale, on code, or in open-ended chat.
- The drafter-dependent mixture distribution is a conceptual difference from standard speculative decoding. The paper derives it and reports that the drafter's layout matters, but the causal reason the layout helps is not established.
- Local-window latent attention and more layers before the latent query are promising but not fully evaluated.
- The effect of RL on speculatively decoded rollouts and agentic tool-trace blocks is left to future work.
- The alphaXiv page's AI overview is not a source; the archive note uses the paper's own text, tables, and the author's X thread only as a discovery pointer.

## 10. Related archive notes

- [Latent feedback for language models](../latent-feedback/README.md): FBT, the full-bandwidth recurrence, multi-pass training, Feedback Shortcut, and other latent-feedback variants.
- [Inference systems](../inference-systems/README.md): speculative and multi-token decoding background.
- [Looped and recurrent transformers](../looped-transformers/README.md): depth-recurrent and temporally recurrent transformer designs.
- Root files: [INDEX.md](../INDEX.md) and [SKILL.md](../SKILL.md).

## 11. References

Primary source:

- Max Yu, Zheyang Xiong, Xi Wang, *Block Recurrent Full-Bandwidth Transformer*, alphaXiv preprint (v2), submitted 23 December 2026, DOI [10.83249/n61d-w517](https://doi.org/10.83249/n61d-w517), [alphaXiv page](https://www.alphaxiv.org/abs/2612.block-recurrent-full-bandwidth-transformer). The paper is an alphaXiv exclusive; the author's X thread (2026-12-23) says arXiv, code, and weights are coming later.

Related works cited by the paper (not separately retrieved for this note unless already covered in the linked archive topic):

- Xi Wang et al., *Full-bandwidth transformer*, arXiv:2608.08888v2.
- Benhao Huang, Xuezhe Ma, Hector Liu, *Feedback Shortcut: Speculative Decoding for Latent Feedback Transformers*, arXiv:2611.28227v1.
- *Block-Recurrent Transformers*, arXiv:2203.07852.
- *T²MLR: Transformer with Temporal Middle-Layer Recurrence*, arXiv:2607.15178v2.
- *Latent Recurrent Transformer*, arXiv:2605.26797v2.
- *Attention Latent Feedback*, arXiv:2611.31154v2.
- *The Temporal Residual*, arXiv:2611.29843v1.
- *P2N: Plug-and-Play NexToken*, arXiv:2610.25076v1.
- ByteDance Seed, *Recycler: Teaching an Old LLM New Tricks* (2026).
- Andrej Karpathy, *nanochat* (2025).
- *Soft-MTP: Multi-Token Prediction Done Right*, arXiv:2610.38331.
- *EAGLE-3: Scaling up Inference Acceleration of Large Language Models via Training-Time Test*, arXiv:2503.01840.
- DFlash 2 and Qwen3.5 blog posts (as cited in the paper).
- ClimbMix, OpenMathInstruct-2, GSM8K, MATH-500, and DeepSeek-V3 MTP (as cited in the paper).
