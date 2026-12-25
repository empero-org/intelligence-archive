# MMView: multiview ensembles for multimodal tabular learning

*Original synthesis for the Intelligence Archive, 2026-12-25. No upstream code, weights, datasets, embeddings, or model artifacts are vendored; the paper, repository, dataset card, and leaderboard are linked, not redistributed. See `PROVENANCE.md` for sources, version pins, licenses, and verification limits.*

MMView is a method for multimodal tabular learning: tables that mix numeric and categorical columns with free-text and image columns. The standard pipeline embeds each text or image column with a pretrained encoder and passes the embeddings, together with the native columns, to a tabular model (the head). Recent work fine-tunes the encoder on the target before fitting the head, which usually improves accuracy. MMView (Sergazinov, Bulgakov, and Babenko, arXiv:2612.40043v1) identifies a flaw in that pipeline: the encoder is fine-tuned on the same rows the head is later fitted on, so it memorizes training labels and the embeddings are more predictive at train time than at test time. The textbook fix, out-of-fold cross-fitting, does not transfer cleanly to embeddings because separately tuned encoders place the same row in different spaces. MMView instead exploits the fact that modern tabular foundation models are already ensembles: it gives each ensemble member its own view of the text and image columns, some from independently fine-tuned LoRA adapters and the rest from frozen encoder layers. The paper reports a new best Elo on the 80-dataset MulTaBench leaderboard and a wider cost-accuracy frontier.

This note covers the MMView method, the memorization and cross-fitting problem it addresses, the ensemble-of-representations design, the MulTaBench results, the compute-accuracy trade-off, the released precomputed embeddings, and the caveats. All quantitative results below are the authors' own reported numbers unless marked as verified against the live leaderboard or repository; none was independently reproduced for this note.

## Boundary with existing archive material

Checked 2026-12-25 against the live repository. No `mmview`, `multimodal-tabular`, or `tabular` topic folder exists, and no archive note covers MulTaBench or MMView. The nearest archive material is:

- [`pretrain-index/multimodal/scientific-robotics/tabular-prior-fitted-networks-tabpfn.md`](../pretrain-index/multimodal/scientific-robotics/tabular-prior-fitted-networks-tabpfn.md) covers TabPFN v2 and TabPFN-2.5 as in-context prior-fitted tabular foundation models. MMView wraps TabPFN-3.5, TabICLv2, and Kumo-Tabular as heads; this note does not re-cover how those tabular foundation models are pretrained, and treats them as black-box ensemble heads.
- [`vision-foundations/README.md`](../vision-foundations/README.md) and the `pretrain-index/multimodal/vision-multimodal/` entries (for example [`dinov3-gram-anchoring.md`](../pretrain-index/multimodal/vision-multimodal/dinov3-gram-anchoring.md)) cover image encoders and pretraining. MMView uses DINOv3 as a frozen or LoRA-tuned feature extractor and E5 as the text encoder; this note does not re-argue their pretraining.
- [`jepa/README.md`](../jepa/README.md) covers joint-embedding predictive architectures. The announcement thread says "No JEPA"; MMView uses frozen encoder layers and LoRA adapters, not a predictive latent objective, so the boundary is stated rather than re-argued.
- [`knowledge-distillation/README.md`](../knowledge-distillation/README.md) covers distillation. MMView is not distillation: it trains no student and transfers no logits; it ensembles predictions from members that read different embeddings.
- [`model-merging/README.md`](../model-merging/README.md) covers weight merging and model soups. MMView does not merge weights or adapters; it keeps the head's native ensemble and assigns each member a different view. The paper's related work cites weight-space ensembles (model soups, robust fine-tuning) as contrast.
- [`scaling-laws/README.md`](../scaling-laws/README.md) covers compute-optimal scaling. MMView's cost-accuracy frontier is an empirical leaderboard measurement, not a scaling law.

## Method map

| Component | What MMView does | Source / setting | Qualification |
| --- | --- | --- | --- |
| Problem | Fine-tuning the encoder on the head's training rows creates a train-test shift in embedding quality; cross-fitting embeddings creates incompatible spaces | arXiv:2612.40043v1, §3.1 | Demonstrated on MulTaBench datasets with E5 and DINOv3 encoders |
| Memorization model | Scalar linear analysis: fine-tuned embedding contains part of the label noise, so the fitted head overweights it | Proposition 3.1, Appendix D | Linear-head assumption; §6.2 checks the effect for in-context heads |
| View assignment | M = 8 views; view v < K reads LoRA adapter v, view v >= K reads frozen layer L - (v - K) | §3.2 | One parameter K in {0,...,M}; default K = 4 |
| Frozen views | Last 8 text layers (5-12 small, 17-24 large), last 2 image layers, cycling when a view requests a deeper layer | §3.2, §4 | Frozen views never see labels and share one embedding space |
| Fine-tuned views | K independently seeded LoRA adapters (seeds 42 to 49), trained jointly in one packed run | §3.2, Appendix A | Rank-16 LoRA on the last 3 transformer blocks; only the dataset's main modality is tuned |
| Heads | TabPFN-3.5 (8 members), TabICLv2 (8 members), Kumo-Tabular (16 members) | §4, Appendix A | Default hyperparameters and native aggregation; member m reads view m mod M |
| Encoders | E5-small-v2 / E5-large-v2 (text), DINOv3 ViT-S/16 / ViT-L/16 (image) | §4 | Small: 12 blocks; large: 24 layers; per-column 30-component PCA per view |
| Cached packed LoRA | Frozen lower blocks cached once; all 8 adapters trained in one batched pass | §3.2, Appendix A | Packed K=8 run takes 1.9x one published fine-tune (small) and 0.54x (large) |
| Benchmark | MulTaBench, 80 datasets (40 core + 40 extended), 6 splits each | §4 | Leaderboard protocol; Elo with 95% bootstrap intervals |
| Released embeddings | Precomputed embeddings for all 80 datasets, both encoder sizes, all six folds | Hugging Face dataset card | Supports every K from 0 to 8; no adapter weights or raw images included |

## The mechanism: memorization, variance, and why frozen views anchor the ensemble

### Condition 1: fine-tuning on the head's training rows biases the head

The pipeline fine-tunes the encoder on the training rows and then fits the tabular head on embeddings of those same rows. The encoder moves each training embedding toward its own label, so the head sees embeddings that are more predictive than the ones it sees at test time. The authors measure this with a linear probe on each view: the probe gap is the probe's score on its training rows minus its score on test rows. Across 6,240 probes, the median gap is 0.090 for fine-tuned views versus 0.036 for frozen-layer views, and fine-tuned views have the larger gap on 78 of 80 datasets. Relative to the frozen last layer, fine-tuning raises the probe score by a median of 0.092 on training rows but only 0.031 on test rows, so about two thirds of the training-row improvement does not transfer.

The paper's Proposition 3.1 gives the mechanism in a scalar linear model. Let the target be y = s + e with signal variance sigma_s^2 and label-noise variance sigma_e^2, and let a fine-tuned encoder output z_tilde = s + gamma*e + xi on its training rows (memorization level gamma in [0,1]) and z = s + xi on new rows. The least-squares head slope on training rows is beta(gamma) = (a + gamma*b)/(a + gamma^2*b + c), which exceeds the test-optimal slope beta* = a/(a + c) for every gamma > 0. The excess test risk is gamma^2 * sigma_e^4 / (sigma_s^2 + sigma_xi^2) + O(gamma^3). Averaging M heads of which K read memorized views and M - K read clean views reduces that excess risk by a factor (K/M)^2. The proposition assumes a linear head; the paper says §6.2 confirms the effect for the in-context heads.

### Condition 2: fine-tuning is also high-variance

Eight LoRA adapters that differ only in seed show a seed-to-seed spread comparable to the mean fine-tuning gain. Across 480 dataset folds, the median gap between the best and worst of the 8 adapters is 3.0% of their mean probe error, while the mean error improves over the frozen last layer by a median of 4.4%. On 39% of folds the seed spread exceeds the mean fine-tuning gain, and on 20% the best fine-tune beats the frozen layer while the worst loses to it. A single fine-tuned encoder is therefore unreliable: on many splits the seed alone decides whether fine-tuning helps.

### Condition 3: cross-fitting embeddings fails on the seam

Out-of-fold cross-fitting is the standard remedy for fitting one model on rows another model saw. Applied to encoders, it needs C + 1 fine-tuned encoders per dataset, each trained on a smaller split, and it splits the context across C embedding spaces. The authors measure the seam directly: a logistic regression that predicts from an embedding which training half a row belongs to has median AUC 0.504 under a single encoder and 0.919 under cross-fitting; test rows are indistinguishable from the half their own pack embedded (0.501) and separable from the other half (0.917). In the cross-fitting experiment (fold 0, small encoders), cross-fitting is no better than a control that embeds all rows with one half's pack, and it ties frozen multiview. MMView with K = 4 beats cross-fitted K = 8 on 59-64 of 80 datasets with 0.7-1.5% lower median error.

The same experiment isolates memorization. With K = 8 and the head reading one half of the training rows, seen fine-tuned views lose to unseen ones on 63-68 of 80 datasets with 1.3-1.7% higher median error. Relative to frozen multiview on the same context, unseen views win on 53-55 of 80 datasets and lower median error by 0.6-0.7%, whereas seen views lose on 45-47 and raise it by 0.3-0.6%. Fine-tuning by itself helps; fitting the head on the rows the encoder was tuned on is what hurts.

### Condition 4: the mix beats both pure variants, and K has a U-shaped curve

MMView has one parameter, the fine-tuning budget K. K = 0 is frozen multiview (no fine-tuning), K = M is fine-tuned multiview (every member gets its own adapter), and intermediate K mixes the two. With small encoders the authors evaluate every K from 0 to 8 for all three heads: the error curve is U-shaped, falling as the first fine-tuned views replace the deepest frozen layers, reaching a flat minimum across K in {2, 3, 4}, and rising again until K = 8 is slightly worse than K = 0. Across all six head-encoder combinations, K = 4 beats K = 0 on 57-63 of 80 datasets and K = 8 on 62-70, while K = 0 and K = 8 are statistically indistinguishable from each other (34-38 wins for K = 8, p >= 0.2). Averaging away seed variance helps but is not sufficient on its own; the frozen views add both a memorization anchor and ensemble diversity. On classification datasets, a single frozen view correctly classifies 21-28% of test rows that all 8 fine-tuned views misclassify. The default assignment of fine-tuned views to positions beats a median of 46% (TabICLv2) and 53% (TabPFN-3.5) of the 70 alternative assignments.

### Condition 5: frozen multiview alone already beats a single fine-tune at low cost

Frozen multiview (K = 0) beats the single fine-tuned baseline on 50-58 of 80 datasets in all six settings, with 0.6-1.6% lower median error and 52-108 Elo points higher, at 6-17% of the fine-tuned baseline's GPU time. The paper's abstract summarizes this as beating the single fine-tuned baseline in 69% of comparisons at 6-17% of its GPU time. K = 0 costs 1.4-2.4 times a single frozen encoding; K = 4 costs twice the fine-tuned baseline with small encoders and 59-62% of it with large encoders (the full K = 8 pack cost is charged to every K > 0, so K = 4 times are worst-case).

### Predictions this account makes

1. The memorization effect is not specific to LoRA or to E5/DINOv3: any pipeline that fine-tunes a representation on the rows a downstream learner consumes should show a probe gap and a train-test shift, and a mix of label-free and label-seen views should reduce it. The paper states this expectation; it is a prediction beyond the tested encoders.
2. The optimal K will depend on dataset size and encoder capacity: smaller datasets and larger encoders should favor more frozen views, because memorization and fine-tuning variance grow as the ratio of labels to encoder capacity falls. This follows from the mechanism but was not swept across dataset sizes in the paper.
3. Non-ensemble heads (a single gradient-boosted tree) will not get the method for free; they need multiple separate fits, so the cost advantage narrows. The paper names this as a limitation.

## Evaluation guidance

A multimodal tabular report that others can build on should state:

1. the head and its native ensemble size, and whether the method uses the built-in ensemble or trains separate models;
2. the encoder names, sizes, and which modality is fine-tuned (MulTaBench fine-tunes only the dataset's main modality);
3. the fine-tuning recipe exactly: LoRA rank, target blocks, learning rate, epochs, early stopping, and seed policy;
4. the view assignment: how many views are fine-tuned (K), which layers the frozen views read, and how views map to ensemble members;
5. the probe gap or another direct measure of train-test embedding shift, not only downstream accuracy;
6. paired comparisons over datasets (win-loss counts, median relative error, Wilcoxon) next to Elo, because Elo intervals are wide;
7. cost accounting: GPU seconds per 1,000 rows, what is charged to K < M, and whether encoding, fine-tuning, fit, and prediction are all included;
8. the benchmark version and dataset count, because MulTaBench grew from the 40 datasets in its paper abstract to the 80-dataset leaderboard used by MMView.

## Limits and open questions

All numbers are the authors' reported results on MulTaBench under their own settings, and none was independently reproduced for this note. The theoretical result (Proposition 3.1) is for a scalar linear head; the paper says §6.2 confirms the effect for in-context heads, but the proposition itself does not cover them. Only the dataset's main modality is fine-tuned, and LoRA is placed in the last three transformer blocks, so the method has not been tested with full fine-tuning or with adapters deeper in the encoder. For ablations the authors always train K = 8 adapters, so reported times for K < 8 are worst-case. The cross-fitting arm embeds test rows with one of the two packs rather than a third encoder trained on all rows, which the authors say favors cross-fitting on the train-test mismatch they measure. MMView relies on the built-in ensembles of tabular foundation models; a non-ensemble head would need multiple separate fits. MulTaBench uses random train-test splits, so temporal and grouped shifts are not evaluated. The released embeddings cover all 80 datasets, both encoder sizes, and all six folds, but include no adapter weights, timing results, or raw images, and the dataset card declares no license tag, so users must consult the source dataset and encoder terms.

Leaderboard status is time-dependent. The paper reports Kumo-Tabular with MMView at K = 4 and large encoders as the highest-rated of 164 entries at Elo 2144 [2073, 2226], ahead of the best published entry (Causilo 1.5 with frozen large embeddings, 1987 [1922, 2069]). A live snapshot of the MulTaBench leaderboard on 2026-12-25 (space revision 859bfd26d007bd5e13ae98a06be3cd65d8c43749) shows 170 entries on the full 80-dataset board, with Kumo-Tabular (MMView-L) at Elo 2065.5 [2008.0, 2129.3], second behind TabPOINT (Frozen-L) at 2074.4, and MMView now listed as an encoding for several models (Kumo-Tabular, TabPFN-4, Causilo 1.5, TabFM, LimiX-2, TabPFN-3.5, TabICLv2). The paper's first-place claim was accurate for the 164-entry board at submission; the live board has since added entries and re-rated. Whether the mix remains best under temporal or grouped shifts, full fine-tuning, and non-ensemble heads is open.

## References

- Sergazinov, Bulgakov, Babenko, Mixing Beats Cross-Fitting: Multiview Ensembles for Multimodal Tabular Learning, arXiv:2612.40043v1 (23 Dec 2026, cs.LG, CC BY 4.0).
- MMView code repository, github.com/yandex-research/mmview, main commit 9010a9979826f9c8939c447f15e9327cf75810cd, MIT License (Copyright 2026 Yandex Research).
- MulTaBench MMView embeddings, Hugging Face dataset mrsergazinov/multabench-mmview-embeddings, revision b6150ab1d084b4810e7f93827e41b7fa192ff95d.
- MulTaBench leaderboard, Hugging Face space multabench/leaderboard, revision 859bfd26d007bd5e13ae98a06be3cd65d8c43749.
- Arazi et al., MulTaBench: Benchmarking Multimodal Tabular Learning with Text and Image, arXiv:2605.10616v1 (11 May 2026).
- MulTaBench repository, github.com/alanarazi7/MulTaBench, MIT License (Copyright 2026 Alan Arazi); MMView pins MulTaBench commit 89fa285f1118b14302d3a6339d6b0ecbbdc4e352.
- Discovery pointer (not a primary source): @YandexResearch on X, 25 Dec 2026, https://x.com/YandexResearch/status/2136455885182349387.
