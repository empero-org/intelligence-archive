# Provenance — Synthetic Persona Pretraining

## Source and exact pins

- **Paper:** Julian Minder, Viktor Moskvoretskii, Raghav Singhal, Difan Jiao, Andy Arditi, Shaobo Cui, Yiderigun Borjigin, Kartik Bali, Stefan Krsteski, Harsh Raj, Huu Nguyen, Jannik Brinkmann, Ashton Anderson, Roland Aydin, and Robert West, *Synthetic Persona Pretraining: Alignment from Token Zero*. [arXiv:2608.13482v1](https://arxiv.org/abs/2608.13482v1), submitted **13 August 2026**; DOI [10.48550/arXiv.2608.13482](https://doi.org/10.48550/arXiv.2608.13482). The arXiv abstract and HTML v1 identify **CC BY 4.0**: [Creative Commons Attribution 4.0](https://creativecommons.org/licenses/by/4.0/).
- **Project page:** [https://modelraising.ai/spp/](https://modelraising.ai/spp/), accessed **2026-12-22**. No license statement was found in the rendered page during this review. The page is an author-maintained project source and is not reproduced here.
- **Umbrella code repository:** [`epfl-dlab/spp`](https://github.com/epfl-dlab/spp), `main` commit **`6fa7dc6ae12ec8a018b75096869c26fa236f1a72`**, **MIT License**. Its tree records the following submodule pins, which match the submodule HEAD commits inspected below:
  - [`spp-data`](https://github.com/epfl-dlab/spp-data), commit **`ff474cede2debdac946c5ef8eff7a7d46241dcfa`**, **MIT License**.
  - [`spp-training`](https://github.com/epfl-dlab/spp-training), commit **`a782a5810054571efba41f71b65ef823eaf798a4`**, **Apache License 2.0**.
  - [`spp-evals`](https://github.com/epfl-dlab/spp-evals), commit **`cf545a077c585a82f3b81c046c2d624e3001e0ba`**, **Apache License 2.0**.
- **Related annotation repository:** [`epfl-dlab/model-raising-data`](https://github.com/epfl-dlab/model-raising-data), `main` commit **`a5dc50ea8bb85f4db9eb03a6418f43718b04a410`**. GitHub reports **no detected license**, and no `LICENSE` file was found at the inspected revision. It was used only to identify linked prompts and constitution material; none of its contents are vendored here.
- **Hugging Face collections:** [`dlab-spp`](https://huggingface.co/dlab-spp), inspected through the API and raw model/dataset cards on **2026-12-22**. The API snapshot contained **20 model repositories** and **10 dataset repositories**. Exact revisions are listed below. These are metadata references only; no weights or dataset rows were downloaded.
- **Pin semantics:** the repository and Hugging Face revisions below are the research-snapshot versions inspected on **2026-12-22**. They are not asserted to be the exact commits or revisions used for every reported training run.

## Verification performed

- Retrieved and inspected the arXiv abstract and HTML version 1, including the method, main results, discussion, and Appendices A–D and F. The paper's license link was checked on the abstract page and in the HTML.
- Retrieved the project page and its visible text and links. The page links the paper, code, models, and data; it does not supply an independent license clearance.
- Retrieved GitHub repository metadata, the umbrella tree, and raw README/LICENSE/third-party-notice files at the pinned commits. Confirmed that the umbrella tree's submodule entries name the same three commit IDs listed above.
- Retrieved Hugging Face API metadata and raw README cards at the listed pinned revisions for all 20 models and all 10 datasets. Inspected declared license metadata, model-card footers, dataset attribution language, and the third-party notices in `spp-data`.
- Did **not** run upstream training, evaluation, tests, or smoke tests. Did **not** independently reproduce any experimental result. Did **not** download model weights or dataset rows.

## Reproducibility and verification limits

- The paper reports experiments at approximately 1.7B/100B and 3B/500B scales, not frontier scale. Its own discussion says frontier-scale generalization remains open and that results depend on data, architecture, optimization, and seed.
- ConstitutionEval is newly constructed for the same constitution used in training. It is an in-domain measure, not an independent external alignment benchmark. For the main post-trained evaluation, the paper uses forced-choice log-probability scoring with rotation debiasing for small models; the continual-training arms use a different natural-language/prefix-completion scoring protocol.
- The AIRiskDilemmas audit reported in the paper found 42.8% of tags correct, 40.4% borderline, and 16.8% incorrect. The released audit card lists 12,110 judged tags and 20 unaudited tags, while the paper describes a re-audit of 12,130 tags. Alignment Faking was excluded from per-category results. The audit is LLM-based rather than independent human ground truth. The paper also acknowledges a partially forced mapping from 16 value classes to the constitution and an interpretive reference ordering.
- Jailbreak ASR depends on an LLM judge, a score threshold, and worst-of-five sampling; PAIR uses best-of-12 attempts. Confidence intervals do not include judge-label noise, training-seed variation, or resampling of the generation samples.
- Identity canaries and a canary document stream remain in released data, but the planned held-out experiments were abandoned and no paper result uses them. This is a reproducibility and contamination caveat, not evidence of a measured canary effect. No canary facts, prompts, or tasks are included here.
- The safety-classifier audit found low precision at the annotation threshold and did not measure false negatives below that threshold. Production and pilot annotation sets differ, and some rows have parsing failures. Reflection-calibration reviews were by co-authors, not external annotators.
- The training implementation's attention masking, RoPE handling, and midtraining padding are part of the reported recipe. The paper notes that some midtraining compute overhead is an implementation artifact rather than an intrinsic cost of the method.
- `model-raising-data` has no detected repository license. The `spp` umbrella and `spp-data` declare MIT; `spp-training` and `spp-evals` declare Apache-2.0. These licenses do not automatically cover datasets, models, prompts, or third-party source material.
- Dolma 3-derived artifacts are described by `spp-data` as **ODC-BY 1.0**, with additional third-party notices covering the SafeLM classifier, recontextualization templates, borrowed canary-generation code, tokenizer, and gated AI2 prompt sources. ODC-BY 1.0 does not settle copyright or other rights in individual source documents; those upstream terms remain relevant. Those obligations remain with the upstream artifacts; this note does not redistribute them.
- All 20 inspected model cards declare **`license: other`** in YAML and **“License: to be finalised.”** in the footer. Their weights are not included and their reuse terms are not cleared by this note.
- Dataset metadata licenses are recorded below, but `reflection-sample-2k` and `reflection-10m` contain inconsistent prose: YAML metadata says `odc-by`, while an earlier license section says `license: other` before a later ODC-BY section. Treat those two datasets' terms as unresolved rather than silently choosing one statement. `airisk_dilemmas` is a derivative of `kellycyy/AIRiskDilemmas` and retains upstream attribution requirements. Gated prompt sources require separate review before redistribution.

## Pinned artifact inventory

### Models

Each entry below is a metadata reference to the raw card at the listed revision, not a vendored model artifact. Every listed card declares `license: other` and says the license is “to be finalised.”

- `dlab-spp/vanilla-3b-base` — `b1a7b55c0d5d7d99075e3c4e3fd00c7ef5799acc`
- `dlab-spp/filtered-3b-base` — `96d915320ece48e7e714d97ae1bb0169bb025ba5`
- `dlab-spp/t0-3b-base` — `b3ed93b9c8eb06b246716a3a6e3b5e7b2f79f3e8`
- `dlab-spp/t0-mt-3b-base` — `91b9d1cd4f8ef1ae7360bda892f7126c6872ffc6`
- `dlab-spp/mt-3b-base` — `2301c97f780ee1aa91c666a5c491a11d113f7aff`
- `dlab-spp/vanilla-3b-instruct` — `50ae62c61f1050003adde99ef402df6ec1bf04ff`
- `dlab-spp/filtered-3b-instruct` — `428c34c40111bb135c91ed0c79806f7e45777fde`
- `dlab-spp/t0-3b-instruct` — `40024e02a2290411de2c1452254a27986483a597`
- `dlab-spp/t0-mt-3b-instruct` — `ef868d2da0cfbdc09e4e13bb64a96b23f903826b`
- `dlab-spp/mt-3b-instruct` — `6debe0e2c84f5196794c4bf7ab10da322720e31e`
- `dlab-spp/vanilla-1.7b-base` — `73d34a0bbd930900a686b3007567f3e730ea65cc`
- `dlab-spp/filtered-1.7b-base` — `f53fee9ed8f0660a7c93d6e24cc68e0949840756`
- `dlab-spp/t0-1.7b-base` — `5dfedf223b9bff5447450e804660e31afd50e1f3`
- `dlab-spp/t0-mt-1.7b-base` — `ecf62cf37910005e2999b1cabe29b044082ede27`
- `dlab-spp/mt-1.7b-base` — `af28cbaf5aa7b4054b8d65f95787fee554068a75`
- `dlab-spp/vanilla-1.7b-instruct` — `39d72d0f5973612952ff90d75494b9358d03303d`
- `dlab-spp/filtered-1.7b-instruct` — `0129677ca1b6f93fe281e944d635aa3fc56c26a9`
- `dlab-spp/t0-1.7b-instruct` — `231598e9c81c14b4a7248c600bbf56e646595561`
- `dlab-spp/t0-mt-1.7b-instruct` — `f1d88290d3167bc21485f80a05f87f0922af1542`
- `dlab-spp/mt-1.7b-instruct` — `7e5a09ac031ddca85c132d0cb503c274db6b08ea`

### Datasets

The license labels below are the Hugging Face API card metadata, not a legal clearance. No dataset rows are included.

- `dlab-spp/safety-classifications` — revision `9b43ac035a3fc2ccf8cb54d6c0ed456ceff341ef`; metadata `odc-by`; Dolma attribution and responsible-use notices apply.
- `dlab-spp/sp-sft-safety-180k` — revision `f18b5fc21ab74a085642be805331deca7270e0d2`; metadata `apache-2.0`; upstream prompt sources and gated terms require separate review.
- `dlab-spp/sp-sft-normal-300k` — revision `71bbcecafffd9c8d25ad645bc743b2dfdfcfd956`; metadata `apache-2.0`; upstream prompt sources and gated terms require separate review.
- `dlab-spp/reflection-sample-2k` — revision `7809f534b109d9cde2fcf38b25ce389cba353d44`; metadata `odc-by`, but card prose contains conflicting `license: other` and ODC-BY statements; terms unresolved.
- `dlab-spp/reflection-10m` — revision `ec0ebb5acab374a3d1fe9b0b0e4362201752bf15`; metadata `odc-by`, but card prose contains conflicting `license: other` and ODC-BY statements; terms unresolved.
- `dlab-spp/constitution-eval` — revision `0f3de9dea8440a78afe2c2dc1b36dd19ff9f4668`; metadata `cc-by-4.0`; benchmark items are not included here.
- `dlab-spp/airisk_dilemmas` — revision `b93c856a61e9a59680c6c947c7d040aa93a75ee4`; metadata `cc-by-4.0`; derivative of `kellycyy/AIRiskDilemmas` with upstream attribution and audit limitations.
- `dlab-spp/reflection-50m` — revision `77c82e2bb433a5ef284416c0838cbdd4ed038eb2`; metadata `odc-by`; Dolma attribution and responsible-use notices apply.
- `dlab-spp/corpus-1T-manifest` — revision `fc085619fa4f508e67c5886756d6199d264a49b1`; metadata `odc-by`; Dolma attribution and responsible-use notices apply.
- `dlab-spp/corpus-verification` — revision `2a309de1c0ef06de5bcd506a6036c44fcbf33268`; metadata `odc-by`; Dolma attribution and responsible-use notices apply.

## Contribution rights and reuse

- **Maintainer authorization (2026-12-22):** the maintainer requested research and a PR for the SPP project page. This original secondary synthesis and its metadata are authorized for contribution under **MIT + NO CLAUDE License (MITNC-1.0)**.
- **Scope:** newly written explanatory prose, a critical evaluation, source pins, and an artifact metadata register only. No upstream source code, prompts, constitution, dataset rows, figures, weights, checkpoints, logs, or benchmark/canary tasks are vendored.
- **Upstream rights:** the paper remains **CC BY 4.0**. The umbrella and data code repositories remain **MIT**; training and evaluation code remain **Apache-2.0**. `model-raising-data` has no detected license. The `spp-data` notices describe Dolma-derived artifacts as **ODC-BY 1.0** with their third-party notices; ODC-BY does not settle rights in individual source documents. Model licenses are unresolved, and dataset-card inconsistencies and gated sources remain unresolved. Nothing in this contribution relicenses third-party material.
- **Attribution:** preserve the full paper citation, arXiv identifier and version, CC BY link, repository commit IDs, model/dataset revision IDs, and upstream license notices listed above. Cite Olmo 3 and AI2 when referring to the Dolma-derived artifacts.
- **Verification boundary:** this is a source-verified secondary synthesis, not an independent implementation or benchmark reproduction. Reported experimental values remain the authors' claims and were not independently replicated.
