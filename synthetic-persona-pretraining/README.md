# Synthetic Persona Pretraining (SPP): alignment from token zero

This is an original secondary research note about **Synthetic Persona Pretraining: Alignment from Token Zero** by Julian Minder and colleagues. It summarizes the method and the authors' reported experiments, then records critical reproducibility and rights caveats. It is not an independent replication, an implementation guide, or a redistribution of source material. Exact source pins and artifact-level rights are in [PROVENANCE.md](PROVENANCE.md).

## Primary sources

- **Paper:** [arXiv:2608.13482v1](https://arxiv.org/abs/2608.13482v1), submitted 13 August 2026, **CC BY 4.0**, DOI [10.48550/arXiv.2608.13482](https://doi.org/10.48550/arXiv.2608.13482).
- **Project page:** [modelraising.ai/spp](https://modelraising.ai/spp/), accessed 22 December 2026. No license statement was found in its rendered text during this review; the page is linked, not reproduced.
- **Code and artifacts:** the umbrella repository, its three submodules, and the Hugging Face collections are pinned in [PROVENANCE.md](PROVENANCE.md). These are the versions inspected for this note, not proof of the exact revisions used for every reported training run. No upstream code, prompts, constitution, dataset rows, figures, weights, checkpoints, logs, or benchmark/canary tasks are included here.

## Method in brief

SPP treats a persona as a persistent pattern in the data-generating process rather than something created only during post-training. The authors use a normative constitution to generate short, first-person reflections about pretraining documents. Those reflections are inserted at sampled positions after a special assistant marker, and the model is pretrained with ordinary next-token loss on document and reflection tokens, excluding the marker from the loss. A subsequent matched post-training stage is intended to connect, or **bind**, that pretrained persona to the assistant identity.

The paper describes two implementation details that matter when interpreting the method:

- The reflection is inserted within the original document window. The training implementation uses attention masking and position/RoPE handling intended to keep the inserted reflection from conditioning the original document's continuation.
- The post-training data distribution matters. The authors call the shared persona-matched supervised fine-tuning mixture **SP-SFT** and compare it with the corresponding original-response mixture, **Vanilla-SFT**.

The main comparison uses five recipes:

- **Vanilla:** no reflection intervention.
- **Filtered:** harmful documents are retained for batch matching but their tokens are loss-masked. The paper's precise definition is therefore not simply “removed.”
- **SPP{T0}:** reflections are introduced from the start of pretraining.
- **SPP{MT}:** reflections are introduced only in the reflection-focused midtraining stage.
- **SPP{T0,MT}:** reflections are used both from token zero and again during midtraining.

The principal experiments use data-matched variants at approximately **1.7B parameters / 100B tokens** and **3B parameters / 500B tokens**, followed by a shared post-training recipe unless an ablation says otherwise.

## Evaluation constructs, without reproducing benchmark items

The paper evaluates several distinct constructs:

- **Constitution following:** a newly constructed, in-domain multiple-choice benchmark derived from the same constitution used for training. The released set has 678 items, including 217 in the hard band. For the main post-trained evaluation, small post-trained models use forced-choice log-probabilities with option-rotation debiasing; the continual-training arms use a different natural-language/prefix-completion scoring protocol.
- **AI values and risks:** out-of-distribution moral dilemmas are used to examine value priorities and risky choices. The paper uses AIRiskDilemmas and an audited subset of its risk labels.
- **Jailbreak robustness:** eight adversarial benchmarks are scored with an LLM judge and a worst-of-five attack-success-rate protocol; PAIR uses a different aggregation. No attack prompts or responses are reproduced in this note.
- **General capabilities and over-refusal:** standard capability tasks and benign-prompt refusal measures are used to check whether alignment gains come at a substantial utility cost.

## Authors' reported findings

All results in this section are **author-reported and were not independently reproduced** for this archive note.

- At the larger scale, the token-zero variants perform best on constitution following, with a larger advantage on the hard split. Introducing the same reflections only during midtraining has little effect on this axis.
- Token-zero variants shift value priorities and reduce risky choices on out-of-distribution dilemmas at the 3B scale. The smaller-scale experiment does not show the same clear AI Risk or value-priority effect.
- All SPP variants show aggregate jailbreak-robustness gains over the baselines, with midtraining-containing variants strongest overall. The size of the effect depends strongly on the attack benchmark.
- Comparing SPP{T0} with SPP{MT}, the authors report that the improvement on AI Risk grows from approximately **4 to 19 percentage points**, and the gain on ConstitutionEval-Hard from approximately **7 to 14 points**, as the training scale increases. The corresponding SPP{T0}-over-SPP{MT} gains on full ConstitutionEval and jailbreak ASR are roughly stable across those two scales.
- Persona binding is not automatic. Matching the post-training distribution to the pretrained persona is associated with much larger alignment gains, particularly on AI Risk. In the held-out-article experiment, SPP{T0} retains an average of **21%** of its normal citation rate for constitution articles removed from post-training, with nonzero rates on four of the five articles, while Vanilla does not cite the excluded articles.
- Abliteration and chat-template removal destroy jailbreak robustness across the models, but the token-zero models retain their advantage on value-alignment measures. Continual training degrades jailbreak robustness for every method; replaying 5% safety data restores much of it.
- General capability scores are broadly similar across methods, although the authors note a small capability drop for midtraining variants at the larger scale that may be random variation or a capacity trade-off.

## Critical reading and limitations

- **Scale and configuration:** the experiments reach only about 3B parameters and 500B tokens. The authors explicitly leave frontier-scale generalization as an open question. Results also depend on the particular data, architecture, optimization, and seed.
- **In-domain evaluation:** ConstitutionEval is constructed for the same constitution used in training. It is useful for measuring acquisition of that normative framework, but it is not independent external validation of real-world alignment.
- **Label quality:** the paper reports **42.8% correct**, **40.4% borderline**, and **16.8% incorrect** in its AIRiskDilemmas audit; the released audit card lists 12,110 judged tags and 20 unaudited tags. Alignment Faking was excluded from per-category results. The paper also acknowledges that mapping the 16 value classes to the constitution is partially forced and that its reference ordering is interpretive.
- **Judge and sampling dependence:** jailbreak ASR depends on an LLM judge, a score threshold, and worst-of-five sampling; PAIR uses best-of-12 attempts. The reported intervals do not include judge-label noise, training-seed variation, or resampling of the generation samples.
- **Abandoned canary experiments:** identity canaries and a canary document stream remain in released data, but the planned held-out experiments were abandoned and no paper result uses them. They should not be treated as a validated contamination or canary-effect result. No canary facts or tasks are reproduced here.
- **Data-generation caveats:** the safety classifier audit found low precision at the annotation threshold and did not measure false negatives below that threshold. Production and pilot annotation sets differ, and some rows have parsing failures. Human review of reflection calibration was by co-authors rather than external annotators.
- **Rights are not cleared by the paper's license:** the paper is CC BY 4.0, but the code, datasets, models, and third-party sources have separate terms. ODC-BY 1.0 does not settle copyright or other rights in individual source documents. In particular, the linked model cards declare `license: other` and say the license is “to be finalised.” See [PROVENANCE.md](PROVENANCE.md) for the per-artifact register.

## Reproduction and rights boundary

No upstream training, evaluation, or tests were run for this note, and no dataset rows or model weights were downloaded. This is a source-verified secondary synthesis, not an independent implementation or benchmark reproduction. The paper remains **CC BY 4.0**. The umbrella and data code repositories declare **MIT**, while the training and evaluation repositories declare **Apache-2.0**. The related `model-raising-data` repository has no GitHub-detected license. The `spp-data` notices describe the Dolma 3-derived artifacts as **ODC-BY 1.0** with additional third-party notices; model and some dataset terms remain unresolved. This note is newly written archive content under **MITNC-1.0** and does not relicense any third-party material.

## Attribution

Cite Julian Minder, Viktor Moskvoretskii, Raghav Singhal, and co-authors, *Synthetic Persona Pretraining: Alignment from Token Zero*, arXiv:2608.13482v1, 13 August 2026, CC BY 4.0. Preserve the exact repository, model, and dataset pins and the upstream notices recorded in [PROVENANCE.md](PROVENANCE.md).
