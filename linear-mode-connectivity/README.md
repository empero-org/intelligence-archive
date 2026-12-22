# Linear mode connectivity and symmetry alignment for independent checkpoints

*Original synthesis for the Intelligence Archive, 2026-12-22. No upstream code, data, weights, or model artifacts are vendored. See [PROVENANCE.md](PROVENANCE.md) for exact versions, licenses, and verification limits.*

Same-base fine-tunes usually share a basin: the coordinate system is inherited from the pretrained model, so [checkpoint merging](https://github.com/empero-org/intelligence-archive/tree/main/pretraining-checkpoint-merging) and [cross-run merging](https://github.com/empero-org/intelligence-archive/tree/main/merging-pretraining-runs) can often average weights directly. **Independently trained** models are harder. Their hidden units, heads, and residual coordinates need not line up; naive interpolation can cross a large loss barrier. This note covers linear mode connectivity (LMC), permutation and rotation symmetries, and the recent work that scales symmetry-aware alignment to Transformer and billion-parameter language models. For the broader post-training merging methods, see [model-merging](../model-merging/README.md).

## What LMC means

Given two parameter vectors `theta_A` and `theta_B`, consider the linear interpolation

```text
theta_lambda = (1 - lambda) * theta_A + lambda * theta_B,   lambda in [0, 1]
```

The **loss barrier** is the maximum excess loss along the path relative to the endpoints (exact definitions vary slightly by paper). The models are **linearly mode connected** if the barrier is small or zero. Two independently trained models are **linearly connected modulo a symmetry** if some functionality-preserving transformation `pi` of one model makes the linear path between `theta_A` and `pi(theta_B)` low-loss. Because many parameter configurations can represent the same function, the way a model is planted in weight space is partly arbitrary; symmetry alignment tries to undo that arbitrariness before averaging.

LMC matters for checkpoint merging because it is the geometric precondition for weight averaging to be meaningful. It is not sufficient by itself: a low interpolation barrier or a low-loss midpoint does not guarantee better downstream accuracy, calibration, or robustness; it says the linear path does not pass through a high-loss region.

## Method map

| Line of work | Core idea | Representative source | Qualification |
| --- | --- | --- | --- |
| LMC under SGD noise | Models trained with different SGD noise become linearly connected after early training | Frankle et al., [arXiv:1912.05671v4](https://arxiv.org/abs/1912.05671v4) | Vision models and lottery-ticket analysis; not a claim about arbitrary independent initializations |
| Transfer within a basin | Fine-tunes from the same pretrained weights stay in the same basin and are close in parameter/feature space | Neyshabur et al., [arXiv:2008.11687v2](https://arxiv.org/abs/2008.11687v2) | Transfer-learning analysis; helps explain why same-base fine-tune merging works |
| Permutation-invariance conjecture | After accounting for hidden-unit permutations, SGD solutions may have no linear barrier | Entezari et al., [arXiv:2110.06296v2](https://arxiv.org/abs/2110.06296v2) | Conjecture with preliminary theory/empirical support; not a general theorem |
| Generalization strategies | Models with similar accuracy can occupy distinct linearly connected clusters/basins | Juneja et al., [arXiv:2205.12411v5](https://arxiv.org/abs/2205.12411v5) | Text classifiers on MNLI/QQP/CoLA; shows a linear barrier can signal different heuristics |
| Git Re-Basin | Match units via activation matching or weight matching to bring independently trained models into one basin | Ainsworth et al., [arXiv:2209.04836v6](https://arxiv.org/abs/2209.04836v6) | MLPs/CNNs/ResNets on MNIST/CIFAR; first zero-barrier LMC for independently trained ResNets; hardness and counterexamples |
| Optimal-transport fusion | Layer-wise optimal transport softly aligns neurons before averaging | Singh and Jaggi, [arXiv:1910.05653v6](https://arxiv.org/abs/1910.05653v6) | CNNs/residual/MLPs on CIFAR/MNIST; non-i.i.d. and different-width settings in the paper |
| Landscaping LMC | “Mountainside and ridge” account of when LMC appears and how barrier height is predicted | Singh et al., [arXiv:2406.16300v1](https://arxiv.org/abs/2406.16300v1) | Topographic model plus theoretical/empirical barrier analysis; vision settings |
| Merging at scale | Study how model size, base quality, and expert count affect merging up to 64B | Yadav et al., [arXiv:2410.03617v1](https://arxiv.org/abs/2410.03617v1) | Fine-tuned experts, 1B–64B, up to 8 experts; larger models merge more easily; methods converge at scale |
| Non-local merging and variance collapse | Permutation alignment can leave activation variance/scale mismatches; rescale/shift outputs per task | Sharma et al., [arXiv:2410.12766v1](https://arxiv.org/abs/2410.12766v1) | “Non-local” experts that changed significantly or lack a common base; output correction is a baseline, not a full solution |
| Permutation-invariance theory | Two-layer ReLU teacher-student analysis of the permutation-modulo barrier | Zhan et al., [arXiv:2503.06001v2](https://arxiv.org/abs/2503.06001v2) | Width-dependent double descent; barrier decays as `O(m^-1/2)` for large enough student width |
| Rotation symmetry in attention | QK/OV attention matrices have continuous rotation/invertible symmetries beyond permutations | Zhang et al., [arXiv:2502.00264v2](https://arxiv.org/abs/2502.00264v2) | Pre-trained Transformer vision/language fusion experiments; rotation matching as a plug-in |
| Generalized LMC for Transformers | Unified symmetry classes: permutations, semi-permutations, orthogonal transforms, general invertible maps | Theus et al., [arXiv:2506.22712v2](https://arxiv.org/abs/2506.22712v2) | First low/zero-barrier connections between independently trained ViTs and GPT-2; multi-model and width-heterogeneous settings |
| Width without permutations | Widening plus softmax temperature calibration can give LMC without permutation search | Ito et al., [arXiv:2510.08023v3](https://arxiv.org/abs/2510.08023v3) | Introduces layerwise exponentially weighted connectivity (LEWC); primarily MLP/CNN/VGG experiments |
| Positional-encoding effects | Sinusoidal encodings preserve attention equivalence structure; RoPE reduces the symmetry group | Tran et al., [arXiv:2606.17830v1](https://arxiv.org/abs/2606.17830v1) | Formal study plus alignment experiments; RoPE makes LMC harder and depends on positional encoding |
| Neuron identifiability | Neuron function classes can allow representation merging without prior alignment even in asymmetric models | Bürgin et al., [arXiv:2606.04754v2](https://arxiv.org/abs/2606.04754v2) | Theoretical framework; conditions for a linear low-loss path; not a scalable algorithm yet |
| MoE LMC | MoE symmetries are permutations of experts and gating; a matching algorithm aligns independently trained MoEs | Tran et al., [arXiv:2509.11348v2](https://arxiv.org/abs/2509.11348v2) | Dense/sparse/shared-expert MoE configurations across datasets/modalities |
| Dual learned matching (LMC-DM) | Jointly optimize continuous Transformer symmetries on both endpoints toward a shared interpolation path | Li and Shen, [arXiv:2606.23607v1](https://arxiv.org/abs/2606.23607v1) | ViTs, Pythia up to 6.9B, OLMo-7B; low barriers; OLMo-7B much higher than Pythia; code linked by paper |
| Reciprocal orthogonality | Search permutations that make each model’s weights and the other’s features orthogonal, reducing interference | Ito et al., [arXiv:2611.13016v1](https://arxiv.org/abs/2611.13016v1) | Less width expansion than permutation-free interpolation; merges across training distributions; merged logits approximate a logit ensemble |

## 1. Permutation symmetry and Git Re-Basin

A standard MLP or Transformer FFN has hidden-unit permutation symmetry: permuting the rows of one layer and the corresponding columns of the next layer leaves the function unchanged. The number of such symmetries is enormous (Git Re-Basin counts more permutations than atoms in the observable universe for modest networks). Git Re-Basin proposes three practical alignment methods:

- **Activation matching:** run both models on data, compute activations, and solve a linear assignment problem at each layer to match units with similar activations.
- **Weight matching:** match units directly from weight similarity, without needing activations.
- **Straight-through / hybrid variants:** use a combination or differentiable relaxation.

The paper reports the first **zero-barrier LMC between independently trained ResNets** (on CIFAR-10), across MLPs/CNNs/ResNets and MNIST/CIFAR-10/CIFAR-100. It also shows that LMC is an emergent property of the training procedure, not of the architecture: it constructs a counterexample where two models with the same architecture are not linearly connected, and notes that a single-basin theory is incomplete. It explores how width and training time affect connectivity and shows that merging two models trained on independent datasets can beat both inputs in test loss (not accuracy). These are important caveats: zero barrier does not automatically mean a better model, and permutation matching itself is a combinatorial optimization problem (the paper gives hardness results and approximations).

**OT-Fusion** ([arXiv:1910.05653v6](https://arxiv.org/abs/1910.05653v6)) approaches the same problem with optimal transport: it computes a soft neuron correspondence between layers via a transport plan and averages the transported weights. It reports one-shot knowledge transfer between models trained on heterogeneous non-i.i.d. data, and shows it can align models of different widths (also used for compression). This is an alternative to discrete permutations; it is still layer-wise and approximate.

**Juneja et al.** add a caution from the other direction: among text classifiers fine-tuned on MNLI/QQP/CoLA, some pairs have large linear barriers and lie in distinct linearly connected clusters, even when they have similar accuracy. The clusters correspond to different generalization strategies (for example, bag-of-words versus syntactic heuristics). A linear barrier can therefore reflect a real behavioral difference, not just an unlucky permutation.

## 2. Beyond permutations: Transformers have continuous symmetries

Transformers have more symmetry than MLP permutations. Attention layers contain QK and OV matrix products that can be transformed by invertible matrices (or orthogonal rotations) while preserving the function. Several papers exploit this:

- **Rotation symmetry** (Zhang et al., 2502.00264): applying a rotation to the query matrix and the inverse rotation to the key matrix preserves the query–key product, and the same idea applies to value/output matrices. It introduces a continuous symmetry family for self-attention and a theoretically optimal parameter matching method; experiments on pre-trained vision and language Transformers report improved fusion.
- **Generalized LMC** (Theus et al., 2506.22712): a unified framework of four symmetry classes—permutations, semi-permutations, orthogonal transformations, and general invertible maps—subsumes prior methods. The paper reports the first low- and zero-barrier linear connections between independently trained Vision Transformers and GPT-2 models, including multi-model and width-heterogeneous settings. It also notes that permutation-only alignment can leave persistent barriers in modern Transformers.
- **LMC-DM** (Li and Shen, 2606.23607): parameterizes residual-stream orthogonal transforms, attention-head permutations, QK/OV invertible transforms, FFN permutations, and GLU rescaling symmetries; initializes from weight matching and then optimizes both endpoints jointly toward a shared interpolation path. It reports near-zero barriers on WikiText for Pythia pairs and small barriers at billion scale, while OLMo-7B remains much harder (see below).
- **Reciprocal orthogonality** (Ito et al., 2611.13016): searches permutations that make each model’s weights and the other model’s features reciprocally orthogonal, suppressing interference so both computations can coexist in the interpolated network. It reports facilitating LMC with less width expansion than permutation-free interpolation, and merging models trained on different data distributions; under temperature calibration, merged logits approximate a logit ensemble.

## 3. Width, temperature calibration, and whether permutations are necessary

Two 2025 papers complicate the “alignment is always necessary” story.

- **Width-dependent theory** (Zhan et al., 2503.06001): for two-layer ReLU teacher-student networks, the LMC barrier modulo permutation decreases to zero at rate `O(m^-1/2)` for sufficiently wide students, independent of input dimension, and shows a double-descent behavior as width grows. This gives a theoretical reason why sufficiently wide models are easier to align; it also explains why narrow models can show a peak in the barrier. The result is for two-layer ReLU networks, not frontier Transformers.
- **No permutations?** (Ito et al., 2510.08023): independently trained models can achieve LMC by simply **widening** them and applying a suitable **softmax temperature calibration**, even without permutations. The paper introduces **layerwise exponentially weighted connectivity (LEWC)**: each layer of the merged network outputs an exponentially weighted sum of the corresponding layers of the original models, so the merged model approximates an ensemble of the originals. This suggests that some of the apparent LMC is due to width and calibration rather than exact symmetry matching. It does not make permutation alignment useless; it changes the conditions under which LMC is observed.

## 4. Positional encodings and architectural symmetries

The symmetry group depends on architecture details:

- **Positional encodings** (Tran et al., 2606.17830): the paper gives a formal study of functional equivalence in attention with sinusoidal and rotary positional encodings (RoPE). Sinusoidal encodings preserve the equivalence structure of vanilla attention, whereas RoPE significantly reduces the symmetry group (enhancing expressivity) and makes linear mode connectivity harder/encoding-dependent. This is a concrete reason why LMC results on vision Transformers or GPT-2 may not transfer unchanged to RoPE-based LLMs.
- **MoE** (Tran et al., 2509.11348): MoE symmetries are characterized by permutations of experts and the gating function; the paper proposes a matching algorithm and reports LMC between independently trained dense, sparse, and shared-expert MoEs across datasets and modalities. This is relevant to merging independently trained MoE checkpoints but remains a research method.
- **Neuron identifiability** (Bürgin et al., 2606.04754): a theoretical framework of effective function classes shows that neural networks can admit large families of approximately equivalent solutions even in structurally asymmetric models, and that neuron identifiability can enable representation merging without prior alignment under certain conditions. This is theory, not a practical large-scale algorithm.

## 5. What happens at large scale?

The scaling-LMC paper (Li and Shen, 2606.23607) is the most direct test on pretrained Transformers. It evaluates independently trained public checkpoint pairs:

- **Pythia base vs deduped** models on WikiText: raw interpolation barriers of **9.89 / 6.28 / 4.99 / 4.60** at 14M / 160M / 410M / 1B fall to **0.86 / 0.18 / 0.37 / 0.23** with LMC-DM (lower is better).
- **Pythia-6.9B:** LMC-DM loss barrier **0.18**.
- **OLMo-7B (base vs Twin-2T):** barrier **1.53**, substantially higher than Pythia-6.9B despite similar scale. The authors conclude that LMC in large models depends on more than parameter count—data, initialization, and optimization dynamics matter.
- **Vision:** ViT-Large maintains above **69%** ImageNet top-1 accuracy along the interpolation path; ViT-Small/Base/Large barriers are **1.11 / 0.882 / 0.66** for LMC-DM (compared with 6.58 / 6.57 / 6.47 for raw interpolation).

The paper's limitations are important: compatible architecture, dimensions, and tokenization are assumed; some architectures have restricted symmetry groups (e.g. RoPE); the method optimizes interpolation loss on data rather than downstream task accuracy; and the OLMo-7B gap shows that “billion-parameter” does not imply “easy to merge.” The code is linked by the paper (`VILA-Lab/Dual-Learned-Matching`) but was not audited or executed here.

The 2410.03617 scale study adds a related caution from **fine-tuned expert merging** (not independent pretraining): across 1B–64B models and up to 8 experts, merging is more effective with strong base models and larger models, and the four popular methods (Averaging, Task Arithmetic, DARE, TIES) behave very similarly at larger scales. It also finds merged models often generalize better than multitask-trained models when merging 8 large experts. That is a different regime from independent-checkpoint LMC, but it shows that “which method” can matter less than scale/base quality.

## 6. Non-local merging and variance collapse

The non-local merging paper (Sharma et al., 2410.12766) studies a harder regime: expert models that changed significantly during pretraining, or do not share a common foundation model. Standard merging methods often fail even after accounting for permutation symmetries. The paper identifies **variance collapse**: the merged model’s activation scale/variance differs from the experts’, so its representations are mis-calibrated even when weights are aligned. It proposes a multi-task correction that rescales and shifts output activations per task to match each expert’s output statistics, reporting significant improvements for several merging methods in non-local settings. This is a baseline/correction, not a complete solution; it reinforces that parameter alignment alone can leave the merged function behaviorally different.

## 7. Practical implications for checkpoint merging

1. **Know which regime you are in.** Same-base fine-tunes usually stay in one basin; independently trained checkpoints may not. LMC modulo symmetry is an empirical property of a particular pair, architecture, and training setup, not a universal law.
2. **Permutation alignment is a first tool, not a universal fix.** For MLP/CNN/ResNet-style models, activation or weight matching (Git Re-Basin) or optimal transport (OT-Fusion) can dramatically reduce barriers. For Transformers, attention symmetries (QK/OV invertible/orthogonal maps, head permutations, residual-space transforms) matter; permutation-only alignment can leave barriers.
3. **Width and temperature calibration can change the picture.** LMC may appear with sufficient width and calibration even without permutations (LEWC). Do not assume that a low barrier implies a specific alignment method was necessary.
4. **Architecture details matter.** Positional encodings (RoPE vs sinusoidal), normalization, GLU/MoE structure, and tied embeddings affect the available symmetry group and the barrier.
5. **Barriers are not downstream metrics.** Optimizing interpolation loss can find a low-barrier path that does not improve downstream accuracy; evaluate the merged model on the target tasks and compare to endpoints and ensembles.
6. **Scale is not monotone.** Pythia-6.9B and OLMo-7B have very different barriers; data lineage and training dynamics matter. Do not extrapolate from small vision models to frontier LLMs.
7. **Report the alignment and its cost.** State which symmetries are searched (and whether discrete permutations or continuous maps), how they are initialized, what data/loss is used for learned matching, and whether the evaluation is an interpolation barrier or a deployed merged model.

## Critical reading and limitations

- Most LMC results are **empirical and setup-specific**. Git Re-Basin/OT-Fusion are primarily vision/MLP/CNN/ResNet results; generalized Transformer and billion-scale results are newer and fewer.
- The permutation-invariance conjecture is not proved in general. Theoretical results often cover two-layer ReLU teacher-student or local quadratic models; they do not imply that every deep independent pair is linearly connected modulo symmetry.
- Width and temperature calibration (LEWC) show that some LMC can arise without permutation alignment; the relationship between width, symmetry, and calibration is still an active area.
- MoE, positional-encoding, and neuron-identifiability papers are recent, and their results are not yet broadly replicated. The 2606.23607 OLMo-7B barrier shows that “scale helps” is not a safe default.
- Non-local merging/variance collapse is mainly a critical/baseline result; the proposed output rescaling/shift is not guaranteed to recover expert performance.
- Code links are for provenance only; no upstream code, data, weights, or checkpoints are vendored or executed here.
- Licenses vary, including CC BY-NC-SA and CC BY-SA for some foundational papers; see [PROVENANCE.md](PROVENANCE.md).

## Related notes

- [Checkpoint merging during pretraining](https://github.com/empero-org/intelligence-archive/tree/main/pretraining-checkpoint-merging)
- [Merging across pretraining runs](https://github.com/empero-org/intelligence-archive/tree/main/merging-pretraining-runs)
- [Weight-averaging mechanisms](https://github.com/empero-org/intelligence-archive/tree/main/weight-averaging-mechanisms)
- [Model merging](../model-merging/README.md)
- [Merging-inspired distributed aggregation](https://github.com/empero-org/intelligence-archive/tree/main/merging-distributed-aggregation)

## Attribution

Cite the individual papers using the arXiv versions in [PROVENANCE.md](PROVENANCE.md). This note is original synthesis and commentary; it does not relicense any paper, code, data, or model.
