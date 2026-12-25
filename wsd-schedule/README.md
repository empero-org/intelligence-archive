# Warmup-Stable-Decay (WSD) Learning-Rate Schedule

*Original synthesis for the Intelligence Archive, 2026-12-24. No upstream code, weights, datasets, or model artifacts are vendored. Every quantitative result below is reported by the cited source; this archive did not reproduce it. See [PROVENANCE.md](PROVENANCE.md) for exact pins, licenses, and verification limits.*

The `pretrain-index` edge graph cites the technique id `wsd-schedule` 16 times, but the upstream entry with that id was excluded from the mirror and later re-included after local correction at [`wsd-schedule.md`](../pretrain-index/optimization/schedules-batching/wsd-schedule.md). This note is original coverage of the schedule under that id: a warmup phase, a long constant-learning-rate stable phase, and a short decay phase.

WSD is a learning-rate schedule, not an optimizer, and it changes how a pretraining run can be reused: the end of the stable phase is a checkpoint that can be branched into several short decay runs instead of committing the whole budget up front. Related material lives in [pretraining checkpoint merging](../pretraining-checkpoint-merging/README.md) (decay-free schedules, weight averaging, and anytime training), [weight averaging mechanisms](../weight-averaging-mechanisms/README.md), and the mirror entries for [mid-training and annealing](../pretrain-index/data/data-mixing-curriculum/mid-training-annealing-cooldown.md), [checkpoint averaging (WSM)](../pretrain-index/optimization/schedules-batching/checkpoint-averaging-wsm.md), [cosine schedules](../pretrain-index/optimization/schedules-batching/cosine-lr-schedule.md), and [linear decay to zero and rsqrt schedules](../pretrain-index/optimization/schedules-batching/linear-decay-to-zero-and-rsqrt-schedules.md).

## 1. The schedule

MiniCPM (Hu et al., 2024) defines WSD over steps `s` with peak learning rate `eta`, warmup end `W`, stable end `T`, and total steps `S`:

```text
WSD(T; s) = (s / W) * eta        for s < W      (warmup)
          = eta                  for W < s < T  (stable)
          = f(s - T) * eta       for T < s < S  (decay)
```

`f` is any decreasing function with `0 < f <= 1`. MiniCPM reports that the warmup length matters little once it is long enough, so the choice that matters is where `T` sits and how the decay behaves. In MiniCPM's experiments the decay phase covers about 10% of total tokens.

Three properties follow from this shape, and each is a reported claim rather than a theorem:

- **The stable phase is reusable.** Because the learning rate is constant up to `T`, the checkpoint at `T` is not tied to a final horizon. MiniCPM reports reusing it: continue at the previous high learning rate for more tokens, then run a decay, and match a cosine schedule at the longer horizon.
- **The decay phase is where the loss drops.** MiniCPM reports a rapid loss decrease as the learning rate starts to fall, reaching or beating cosine at the same total budget. In its analysis the weight updates track the learning-rate magnitude, with large updates before the decay producing little loss reduction.
- **Decay length is a real budget.** MiniCPM reports that a 10% decay reaches the best results from stable checkpoints at 40N, 60N, and 80N tokens, while a 2.5% decay falls short.

## 2. What the evidence covers

| Source | Setting | Reported result (author-reported) |
|---|---|---|
| MiniCPM (arXiv:2404.06395) | 0.036B to 2.4B models, own data | Introduces WSD; ~10% decay sufficient, 2.5% insufficient; stable checkpoint reusable for continued training; WSD enables data-model scaling measurements without retraining from scratch; a much higher compute-optimal data-to-model ratio than Chinchilla is derived |
| Hägele et al. (arXiv:2405.18392, NeurIPS 2024 spotlight) | Constant LR plus cooldown, with stochastic weight averaging | Constant LR with cooldowns scales predictably and reliably similar to cosine; stochastic weight averaging improves performance along the training trajectory at no extra training cost; fewer but reusable runs cut compute for scaling experiments |
| Llama 3 (arXiv:2407.21783) | 405B, 15.6T-token run | During annealing on the final 40M tokens the learning rate is linearly annealed to 0 at a 128K context, with an adjusted data mix |
| DeepSeek-V3 (arXiv:2412.19437) | 671B MoE, 14.8T tokens | Not WSD, but a related two-stage design: linear warmup over 2K steps to 2.2e-4, constant to 10T tokens, cosine decay to 2.2e-5 over 4.3T tokens, then two constant steps (2.2e-5 for 333B tokens, 7.3e-6 for the remaining 167B) |
| OLMo 2 (arXiv:2501.00656) | 7B, 13B, 32B | Also not WSD: stage 1 warms up over 2,000 steps and cosine-decays to 10% of peak; the 5% to 10% FLOP mid-training stage linearly decays the learning rate to zero on a curated mix |

The pattern in the last three rows is worth stating plainly: published frontier runs use the decay phase as a data-shift window as often as they use it as a pure schedule. The decay is where [mid-training and annealing](../pretrain-index/data/data-mixing-curriculum/mid-training-annealing-cooldown.md) happen.

## 3. Decay-phase knobs

- **Decay fraction.** MiniCPM's 10% is the reported default; a 2.5% decay did not converge to the same loss in its experiments. Very short decays are cheap to evaluate but leave performance on the table.
- **Decay shape.** Linear, cosine, and `1 - sqrt` decays all appear in practice; see [linear decay to zero and rsqrt schedules](../pretrain-index/optimization/schedules-batching/linear-decay-to-zero-and-rsqrt-schedules.md) and [cosine schedules](../pretrain-index/optimization/schedules-batching/cosine-lr-schedule.md). The decay shape interacts with the data mix when the mix also changes.
- **Final learning rate.** Decaying to zero and decaying to a small fraction of peak are different choices; Llama 3 anneals linearly to 0, OLMo 2 decays stage 1 to 10% of peak and stage 2 to zero.
- **Starting learning rate.** Decay starts from the stable value `eta`. A checkpoint taken mid-stable phase is the usual branch point, so the branch inherits the same `eta` and only `f` differs.
- **Data during decay.** The annealing literature reports large downstream gains from shifting the data mix during the decay; see the mid-training mirror entry and the topic notes linked there.

## 4. Branching, averaging, and reuse

Because the stable checkpoint is fixed, WSD makes cheap branching possible: run several short decays with different data mixes, seeds, or decay shapes, then keep the best or merge them. The archive covers the merge side in [pretraining checkpoint merging](../pretraining-checkpoint-merging/README.md) and [weight averaging mechanisms](../weight-averaging-mechanisms/README.md); the mirror entries [checkpoint averaging (WSM)](../pretrain-index/optimization/schedules-batching/checkpoint-averaging-wsm.md) and [schedule-free optimization](../pretrain-index/optimization/optimizers/schedule-free-optimization.md) are relevant. Anytime Pretraining (arXiv:2602.03702) tests horizon-free alternatives (constant or polynomial learning rates with iterate averaging) and reports tracking a tuned cosine envelope across a wide range of budgets; the archive note records that WSD is described there as nearly anytime but still needing separate decay branches at different budgets.

The stable-phase checkpoint is also the natural point to fork [mid-training and annealing](../pretrain-index/data/data-mixing-curriculum/mid-training-annealing-cooldown.md) runs, and the point where [checkpoint merging during pretraining](../pretraining-checkpoint-merging/README.md) starts from.

## 5. Pitfalls

- **Reporting a stable-phase checkpoint as the result.** Loss at `T` is not the schedule's final loss. MiniCPM reports a large loss drop in the decay; evaluating at `T` understates the schedule and overstates the gap to cosine.
- **Comparing schedules at different horizons.** Cosine is tuned to a fixed total budget; WSD is designed to be re-decayed. A fair comparison uses the same token budget and the same decay allowance for both.
- **Too short a decay.** A 2.5% decay fell short in MiniCPM's experiments. If decay is used to screen many branches, report the decay length with the result.
- **Changing the data mix and the decay shape together.** When both move, the effect cannot be attributed to either; the annealing literature varies the mix at fixed decay, and the schedule literature varies the decay at fixed data.
- **Weight averaging without a decay.** Averaging iterates or checkpoints is a separate lever from decay. The archive's [pretraining checkpoint merging](../pretraining-checkpoint-merging/README.md) note records that whether merging can replace decay is setup-dependent and not settled.
- **Reusing the high learning rate without re-annealing.** Continuing at the stable rate from `T` gives an intermediate checkpoint; it is the subsequent decay that produces the reported result.

## 6. What this note does not establish

- No result was independently reproduced; all numbers are author-reported at the cited scales.
- MiniCPM's evidence is at small model scale (0.036B to 2.4B) with its own data; transfer to frontier-scale runs is not established by that paper. The frontier examples cited here (Llama 3, DeepSeek-V3, OLMo 2) are not WSD runs and are included to show how published decay phases are actually configured, not as WSD evidence.
- Hägele et al. use constant learning rates with cooldowns and stochastic weight averaging, which is adjacent to WSD but not the same recipe; the archive keeps them separate.
- The claim that WSD enables cheaper scaling-law measurement is reported by MiniCPM and related to the reusable-run argument in Hägele et al.; this note does not verify the cost accounting.
- Whether decay can be replaced by checkpoint averaging is not settled; see the linked topic note.

## 7. Related archive notes

- [Pretraining checkpoint merging](../pretraining-checkpoint-merging/README.md): decay-free schedules, WSM, anytime training, and what is known about replacing decay with merging.
- [Weight averaging mechanisms](../weight-averaging-mechanisms/README.md): why averaging iterates or checkpoints helps and when it fails.
- [Pretraining data mixing](../pretraining-data-mixing/README.md) and the mirror entry on [mid-training and annealing](../pretrain-index/data/data-mixing-curriculum/mid-training-annealing-cooldown.md): the data side of the decay phase.
- Mirror entries: [cosine schedules](../pretrain-index/optimization/schedules-batching/cosine-lr-schedule.md), [linear decay to zero and rsqrt schedules](../pretrain-index/optimization/schedules-batching/linear-decay-to-zero-and-rsqrt-schedules.md), [checkpoint averaging (WSM)](../pretrain-index/optimization/schedules-batching/checkpoint-averaging-wsm.md), [schedule-free optimization](../pretrain-index/optimization/optimizers/schedule-free-optimization.md), [AdamW](../pretrain-index/optimization/optimizers/adamw-decoupled.md), [critical batch size and batch warmup](../pretrain-index/optimization/schedules-batching/critical-batch-size-and-batch-warmup.md).

## References

- Shengding Hu et al. *MiniCPM: Unveiling the Potential of Small Language Models with Scalable Training Strategies.* arXiv:2404.06395v3 (2024). License: CC BY 4.0.
- Alexander Hägele, Elie Bakouch, Atli Kosson, Loubna Ben Allal, Leandro Von Werra, Martin Jaggi. *Scaling Laws and Compute-Optimal Training Beyond Fixed Training Durations.* arXiv:2405.18392v3 (2024; NeurIPS 2024 spotlight). License: CC BY-SA 4.0.
- Meta AI. *The Llama 3 Herd of Models.* arXiv:2407.21783v3 (2024). License: arXiv non-exclusive distribution.
- DeepSeek-AI. *DeepSeek-V3 Technical Report.* arXiv:2412.19437v2 (2024, updated 2025). License: arXiv non-exclusive distribution.
- Team OLMo (Pete Walsh, Luca Soldaini, Dirk Groeneveld, et al.). *2 OLMo 2 Furious.* arXiv:2501.00656v3 (2024, updated 2025). License: CC BY 4.0.
- Alexandru Meterez, Pranav Ajit Nair, Depen Morwani, Cengiz Pehlevan, Sham Kakade. *Anytime Pretraining: Horizon-Free Learning-Rate Schedules with Weight Averaging.* arXiv:2602.03702v2 (2026). License: CC BY 4.0; pins as recorded in [pretraining checkpoint merging](../pretraining-checkpoint-merging/PROVENANCE.md).
