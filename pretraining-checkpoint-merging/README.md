# Checkpoint merging during LLM pretraining: decay-free schedules, soups, and iterate averaging

*Original synthesis for the Intelligence Archive, 2026-12-22. No upstream code, data, weights, or model artifacts are vendored. See [PROVENANCE.md](PROVENANCE.md) for exact versions, licenses, and verification limits.*

This note is about **merging checkpoints saved along a pretraining trajectory** or during the stable phase of a single run. That is a different setting from post-training task arithmetic: there the donors are fine-tunes of a shared base, while here the checkpoints are snapshots of the same run at different token budgets. The shared lineage already puts the snapshots in a common coordinate system, so the main questions become *which* checkpoints to average, *how* to weight them, *when* averaging helps, and whether averaging can replace or reshape the learning-rate (LR) schedule. For fine-tune merging, task vectors, TIES/DARE, and coefficient search, see the separate [model-merging](../model-merging/README.md) note. For merging checkpoints across different runs, data mixtures, or branches, see [merging-pretraining-runs](https://github.com/empero-org/intelligence-archive/tree/main/merging-pretraining-runs). For the underlying geometry and failure modes, see [weight-averaging-mechanisms](https://github.com/empero-org/intelligence-archive/tree/main/weight-averaging-mechanisms).

## Method map

| Family | Core idea | Representative source | Qualification |
| --- | --- | --- | --- |
| Checkpoint averaging (NMT) | Average parameters of the last few checkpoints of one training run | Gao et al., [arXiv:2210.11803v1](https://arxiv.org/abs/2210.11803v1) | Small, robust gains; weighted averaging, gradient steps, and learned interpolation weights gave little extra gain on the flat landscape studied |
| LAWA / early weight averaging | Average a sliding window of recent checkpoints during pretraining, especially at high LR | Sanyal et al., [arXiv:2306.03241v2](https://arxiv.org/abs/2306.03241v2) | High-LR, early-to-mid training; main text reports distant checkpoints amplifying gains, but a Pythia-1B appendix ablation favors more recent/smaller spacing; beat EMA/SWA in reported setups |
| Bayesian-optimized checkpoint merging | Merge adjacent late-stage checkpoints with a pairwise weight chosen by Bayesian optimization on a held-out set | Liu et al., [arXiv:2403.19390v2](https://arxiv.org/abs/2403.19390v2) | Adjacent late checkpoints help; distant and early-pretraining merges degrade; requires a held-out set |
| PMA (Pre-trained Model Averaging) | Average checkpoints from the stable phase; use SMA/WMA/EMA; apply merged weights as initialization or recovery | Li et al., [arXiv:2505.12082v3](https://arxiv.org/abs/2505.12082v3) | Large-scale internal study; SMA often sufficient; interval scales with model size; merging can simulate annealing and help after loss spikes |
| WSM (Warmup-Stable and Merge) | Replace LR decay with a weighted average of checkpoints; derive merge weights from a desired decay profile | Tian et al., [arXiv:2507.17634v2](https://arxiv.org/abs/2507.17634v2) | Decay-free schedule; merge duration is the most important factor; mean and 1-sqrt weights beat EMA; merging and decay were not complementary |
| Anytime Pretraining | Constant or polynomial LR plus iterate averaging; horizon-free schedules | Meterez et al., [arXiv:2602.03702v2](https://arxiv.org/abs/2602.03702v2) | 150M/300M models, AdamW without weight decay; close to cosine across 1×–32× Chinchilla; hyperparameter choice at 4× is heuristic |
| Extra-Merge | Extrapolate along the rank-1 direction of merged checkpoints | Zhou et al., [arXiv:2605.26484v1](https://arxiv.org/abs/2605.26484v1) | Training-free but requires validation-loss line search; goes beyond the convex hull; tested up to 2B and Pythia-12B |
| PACE | Train the live weights to improve the returned EMA rather than the raw final iterate | Au and Block, [arXiv:2606.25086v2](https://arxiv.org/abs/2606.25086v2) | Wrapper around AdamW; extra copy of model weights; theory plus GPT-2 124M pretraining and 1–2B SFT |
| TSA (Terminal Shrinkage Averaging) | Interpolate between the raw final iterate and the average of the last K checkpoints | Ousherovitch and Wang, [arXiv:2609.25482v1](https://arxiv.org/abs/2609.25482v1) | Interior shrinkage optimum; terminal LR floor and output estimator interact; depth-12/22 NanoChat; at depth 22 the seed mean passed CORE threshold but only one of three seeds individually exceeded 0.256525, so the record claim is preliminary |
| QAM (Quadratic-Accurate Merging) | Match the second-order behavior of a sequential LR-decay reference using checkpoint-index moments | Wang et al., [arXiv:2609.35168v1](https://arxiv.org/abs/2609.35168v1) | Sparse Adam histories are a design heuristic; short windows mixed, intermediate/long windows favorable on two public trajectories |
| Lag–noise weight averaging (LNWA) | Choose averaging kernel on a Pareto frontier between temporal lag and spatial noise | Wang et al., [arXiv:2610.05329v1](https://arxiv.org/abs/2610.05329v1) | Aimed at the pretraining-to-quantization transition; best kernel depends on quantization precision |
| Documented practice: checkpoint soups | Anneal several times with different data orders or mixture variants and average the resulting models | OLMo 2, [arXiv:2501.00656v3](https://arxiv.org/abs/2501.00656v3); Instella-MoE, [arXiv:2609.00791v1](https://arxiv.org/abs/2609.00791v1) | Cross-run practice, not single-trajectory averaging; covered in [merging-pretraining-runs](https://github.com/empero-org/intelligence-archive/tree/main/merging-pretraining-runs) |

## What the evidence says

### 1. The basic effect is real, but it is regime-dependent

Checkpoint averaging is not a universal improvement. In the NMT study, simple averaging gave a small, robust BLEU gain; weighted averages, one-shot gradient steps, and learned interpolation weights did not add much on the flat surface between converged checkpoints. In modern LLM pretraining, the gains are larger and more systematic when the checkpoints come from a **late, stable or high-LR phase** (LAWA reports early-to-mid gains under high LR) and are close enough on the trajectory to remain in the same low-loss region.

The sharpest early-pretraining negative result is from the Bayesian-optimization study: merging Baichuan2 checkpoints at 220B and 440B tokens failed to beat the stronger checkpoint, while merging adjacent late checkpoints around 2T tokens often helped. The same paper found that merging distant checkpoints could degrade sharply even late in training. This is consistent with the later PMA and WSM findings: **adjacent, late-stage checkpoints are the safe regime; distant or early checkpoints are not**.

LAWA adds a second condition: high learning rates. In nanoGPT-2 models at 125M, 355M, and 770M parameters trained on OpenWebText (9B tokens), LAWA’s best reported validation losses were **2.917, 2.819, and 2.908**, versus **2.963, 2.855, and 2.977** for the original training run and **2.949, 2.845, and 2.968** for EMA. The main text reports larger gains at higher LR and when checkpoints were sampled farther apart (especially for larger models), but the Pythia-1B appendix ablation found smaller spacing (ν=1K/2K) worked better than stale weights (up to 10K); spacing is therefore setup-dependent. The paper also reports gains on Pythia 1B–12B (207B tokens). This is author-reported and was not replicated for this note.

### 2. Merge window and schedule matter more than the weighting trick

The most practical finding across the 2025–2026 papers is that **how much of the trajectory you average** matters more than the choice among simple weighting schemes.

- **WSM** reports that merge duration—the token window covered by the merged checkpoints—is the most critical factor, more important than checkpoint interval or the number of checkpoints. In its Ling-mini setup (16.3B-parameter MoE, 1.4B active, a branch from a 10.2T-token checkpoint trained for 400B more tokens), larger windows helped up to a point and then showed diminishing returns. Mean averaging and a 1-sqrt decay-matched weighting slightly beat EMA; the abstract reports **+3.5% on MATH, +2.9% on HumanEval, and +5.5% on MMLU-Pro** over WSD, while the main text reports up to **2.7, 2.4, and 2.1 points** on those benchmarks. Those two presentations should not be conflated.
- **PMA** (Li et al.) reports that the optimal checkpoint interval scales with model size in its internal runs: roughly **4B tokens for 0.7B/7B models, 8B for 1.3B/13B, and 80B for 10B/100B**. It also reports that, once training is complete, merging more checkpoints helps: in its comparison, **N=3 was nearly 1 point lower than N=15**, and the paper used N=10 for later experiments. Earlier in training, large intervals could include unstable weights and hurt.
- **QAM** makes the window dependence explicit: at short windows its second-order-corrected coefficients were mixed relative to WSM (QAM lower in 21 of 36 comparisons), while at intermediate and long windows they were more favorable (28/36 and 29/36 wins). The four intermediate/long linear-profile QAM merges exceeded the latest checkpoint in **45/60** task comparisons.
- **TSA** shows that the best amount of averaging can be *partial*: interpolating between the raw final iterate and a uniform average of the last K checkpoints had an interior optimum on its depth-12 NanoChat runs. At the 5% terminal LR floor, the best tested shrinkage was **α=0.40** with a BPB improvement of **0.000794 ± 0.000087**; a predeclared confirmation setting of **α=0.55** gave **0.000711 ± 0.000098**, while full uniform LAWA was worse than the raw final iterate by **0.000734 ± 0.000172**. These are small effects on a controlled setup.

The practical reading is that the **merge window, checkpoint spacing, and late-phase schedule** should be tuned before adding an elaborate coefficient method.

### 3. Decay-free schedules and “anytime” training are promising but conditional

A major motivation for checkpoint merging is to avoid a horizon-dependent LR decay. WSM (Warmup-Stable and Merge) formalizes the correspondence: averaging checkpoints with weights `c_j` is equivalent to applying a synthetic decay profile `w_i` to the recorded gradient updates, with `c_k = w_k`, `c_j = w_j - w_{j+1}`, and `c_0 = 1 - w_1` for a non-increasing `w`. It then holds the LR constant and merges checkpoints from the stable phase. The model can be extended without rolling back to a pre-decay checkpoint, and the merged model is a cheap proxy for what an annealed model would look like.

Anytime Pretraining tests horizon-free alternatives on 150M and 300M Llama-style models: constant LR with an EMA of iterates and a `1/sqrt(t)` schedule with an EMA both track a well-tuned cosine envelope closely across **1×–32× Chinchilla** (150M up to 32×; 300M up to 16×). WSD is described as “nearly anytime” but still needs separate decay branches at different budgets. The theoretical contribution covers infinite-dimensional Gaussian linear regression with power-law spectra and gives a `1/t^γ` schedule for a regime where constant LR is not minimax-optimal.

Two qualifications keep this from being a universal replacement claim:

- The **When, Where and Why to Average Weights?** study across seven AlgoPerf workloads finds that averaging speeds up training (an estimated **12% reduction in GPU-hours** to reach the validation target across the suite) and mildly improves generalization, but **combining averaging with LR annealing was best**; averaging did not fully replace LR schedules in the variants tested. Its seven workloads are tabular CTR (Criteo), medical image reconstruction (FastMRI), image classification, graph prediction, machine translation, and two speech tasks; a separate 124M GPT-2/FineWebEdu experiment (5B tokens) found LAWA and EMA both shorten time-to-target by roughly 30%, and tuned EMA matched LAWA at lower memory.
- WSM itself finds that **merge-then-decay** and **decay-then-merge** gave no additional gain over either mechanism alone; it describes merging and decay as alternative routes to a similar optimization effect, not complementary ones. Its MoE result also has a trade-off: WSM had lower router load-balancing violation (max 0.545 vs 0.601, min 0.201 vs 0.322) but a slightly higher language-modeling loss (0.697 vs 0.675).

So “checkpoint merging replaces LR decay” is better stated as: **under the right late-phase setup, averaged checkpoints can match or beat a tuned decay baseline and give a horizon-free workflow; whether that holds at a new scale, optimizer, or data order must be tested.**

### 4. Coefficient design is moving from uniform averages to structured kernels

The simplest recipe—uniform averaging over a late window—is still the most robust default in several large studies. PMA reports that SMA, WMA, and EMA differences become negligible late in training (WMA helped early at 204B tokens in one model); Mix Merge and Trajectory Soup also found uniform weighting hard to beat in their settings (see the cross-run note). But three newer lines refine the kernel:

- **WSM’s decay-matched weights** give a small edge over simple mean in its Table 3 (overall average 64.06 vs 63.95; both above EMA at 63.01 and decay at 62.67).
- **TSA** shows that a partial average can beat both the final iterate and a full average when the terminal LR remains active.
- **LNWA** decomposes the averaged model’s deviation into **temporal lag** (genuine training progress sacrificed by averaging older checkpoints) and **spatial noise** (stochastic fluctuation suppressed by averaging), and derives a kernel family on the lag–noise Pareto frontier. Its theory predicts that lower quantization precision favors less noise (more averaging), while higher precision favors less lag (more weight on recent checkpoints). The reported ranking reversal between WMA and LAWA on OPT-125M between 4-bit and 2-bit PTQ is the motivating example. This is a useful conceptual bridge between averaging-window choice and deployment precision.

### 5. Merging as a diagnostic and a recovery tool

Two applications go beyond “produce a slightly better final model”:

- **Annealing simulator.** PMA and WSM both report that merging checkpoints from the stable phase can predict the performance of a later annealed model without running a full decay. PMA says this works even early in a cosine-decay phase; WSM says a merge from a constant-LR run mirrors a true LR anneal in its setup. This is useful for comparing data mixtures or training progress cheaply, but it is a proxy, not a guarantee.
- **Training stabilization / spike recovery.** PMA reports “PMA-init”: initializing continued pretraining or SFT from a checkpoint average produced smoother GradNorm curves. In a small 330M/3.3B MoE run with an unusually high LR (6e-3) that suffered a loss spike, merging three checkpoints saved before the collapse and resuming stabilized training. The SFT evidence was less consistent: occasional gains, no consistent harm, but not a reliable improvement. This is one of the more practically distinctive uses of checkpoint averaging.

## Practical guidance

A useful pretraining checkpoint-merging report should state:

1. the exact model, tokenizer, optimizer, batch size, LR schedule, and data stage; whether the run was constant-LR or decaying;
2. the merge window in tokens, checkpoint spacing, number of checkpoints, and whether weights are uniform, decay-matched, exponential, or optimized;
3. how the merge was selected: fixed recipe, validation grid, Bayesian optimization, or a learned coefficient rule; the size and provenance of the selection set;
4. the **best single checkpoint**, the **best single-run average**, and the **best decay/annealing baseline** under the same evaluation conditions;
5. the absolute scores and sample sizes, plus the evaluation/training compute spent choosing the checkpoint and weights;
6. whether the merged model was used only for inference or also as an initialization for continued training, SFT, or RL.

Useful defaults supported by the reviewed studies:

- Prefer **late, adjacent checkpoints from a stable or high-LR phase**; avoid merging early and distant checkpoints without evidence that they lie in the same basin.
- Start with **uniform averaging over a reasonably long recent window**; tune the window before tuning coefficients.
- If you need a horizon-free workflow, evaluate a **constant-LR + EMA or decay-matched merge** against a tuned WSD (Warmup-Stable-Decay) or cosine baseline at multiple horizons.
- If you use a selected subset or weights, hold out an evaluation set and report the selection procedure; validate that gains survive a separate test set.
- For PTQ, treat the averaging kernel as a deployment-dependent choice: a kernel that is best at high precision may lose at low precision.

## Critical reading and limitations

- Most results are **author-reported** and were not independently reproduced for this note. Several studies use internal or unreleased models and corpora (PMA), or small model scales (LAWA up to 12B Pythia; Anytime 150M/300M; Extra-Merge up to 2B; QAM 3B/9B; TSA depth-12/22 NanoChat). Scale-transfer is not established in general.
- “Merging replaces LR decay” is **not settled**. WSM and Anytime Pretraining show competitive or better results in their settings; the AlgoPerf study finds averaging complements annealing rather than replacing it; WSM finds merge+decay not complementary. These can all be true because schedules, scale, data, and baselines differ.
- Gains are often **small** (sub-0.001 BPB in TSA; about +0.6 point average on Pythia-12B in Extra-Merge) and may be within noise at small sample sizes. TSA's depth-22 result is preliminary: the seed mean exceeded the CORE threshold, but only one of three seeds individually exceeded 0.256525.
- Several methods require **validation loss for selection** (Extra-Merge line search, TSA tuning, Bayesian-optimized weights). That cost and the risk of selection overfitting should be stated. QAM instead reports retrospective task-wise maxima, which is a different selection caveat.
- Checkpoint storage and memory are real costs. Online sliding-window merging reduces storage; PACE adds an extra model copy; EMA methods often maintain a shadow weight buffer. Offline methods need enough checkpoint history for the merge window.
- The theory in these papers is mostly **local quadratic** or convex analysis. It explains why averaging can reduce variance and why an interior shrinkage can be optimal, but it does not guarantee a specific downstream gain.
- No upstream code, data, weights, checkpoints, figures, or logs are vendored here. Licenses differ by paper (see [PROVENANCE.md](PROVENANCE.md)).

## Related notes

- [Model merging](../model-merging/README.md): post-training task arithmetic, interference, and coefficient search.
- [Merging across pretraining runs](https://github.com/empero-org/intelligence-archive/tree/main/merging-pretraining-runs): data-mixture merges, trajectory soups, continual-pretraining experts, and independently trained models.
- [Weight-averaging mechanisms](https://github.com/empero-org/intelligence-archive/tree/main/weight-averaging-mechanisms): lag–noise, rank-1 subspaces, schedule–estimator interaction, reconstruction limits, and hidden costs.
- [DiLoCo and the low-communication outer-optimizer family](https://github.com/empero-org/intelligence-archive/tree/main/diloco-family): iterative model merging as a distributed-training primitive.
- [Decentralized and federated training](https://github.com/empero-org/intelligence-archive/tree/main/decentralized-federated-pretraining): global merging, data sovereignty, and heterogeneous peers.

## Attribution

Cite the individual papers listed in the method map using the arXiv versions recorded in [PROVENANCE.md](PROVENANCE.md). This note is original synthesis and commentary; it does not relicense any paper, code, data, or model artifact.
