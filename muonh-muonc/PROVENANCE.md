# Provenance — MuonH and MuonC

## Source and exact pins

- **Hyperball paper:** Kaiyue Wen, Xingyu Dang, Kaifeng Lyu, Tengyu Ma, and Percy Liang, *Fantastic Pretraining Optimizers and Where to Find Them II: Hyperball Optimization*, arXiv:2606.16899v2, **25 October 2026**.
  - Abstract: <https://arxiv.org/abs/2606.16899v2>
  - HTML: <https://arxiv.org/html/2606.16899v2>
  - PDF: <https://arxiv.org/pdf/2606.16899v2>
  - PDF SHA-256: `3373c5a4975d28c41b835a885edf762f5f4453c4804fe7c153437765cef5632d`.
  - License displayed on the paper: **CC BY 4.0** (<https://creativecommons.org/licenses/by/4.0/>).
- **Corrected-weight-decay paper:** Aaron Defazio, *Why Gradients Rapidly Increase Near the End of Training*, arXiv:2506.02285v1, **2 June 2025**.
  - Abstract: <https://arxiv.org/abs/2506.02285v1>
  - HTML: <https://arxiv.org/html/2506.02285v1>
  - PDF: <https://arxiv.org/pdf/2506.02285v1>
  - PDF SHA-256: `768a554b81c7b48ac4045e8842645cfab22e02ccf8acfc46d46e4bc12a830d10`.
  - License displayed on the paper: **CC BY 4.0** (<https://creativecommons.org/licenses/by/4.0/>).
- **Implementation:** `tonyf/muonium`, inspected commit `8d3d7c367faca061821b837f4375c53a7d5518b5` (2026-12-16).
  - Repository: <https://github.com/tonyf/muonium>
  - Pinned README: <https://raw.githubusercontent.com/tonyf/muonium/8d3d7c367faca061821b837f4375c53a7d5518b5/README.md>
  - Pinned license: <https://raw.githubusercontent.com/tonyf/muonium/8d3d7c367faca061821b837f4375c53a7d5518b5/LICENSE.md>. The file is headed **The MIT License (MIT)** and carries `Copyright (c) 2011-2026 Dream3D, Inc.`
  - Pinned MuonH implementation: <https://raw.githubusercontent.com/tonyf/muonium/8d3d7c367faca061821b837f4375c53a7d5518b5/src/muonium/optim/algorithms/hyperball.py>
  - Pinned MuonC implementation: <https://raw.githubusercontent.com/tonyf/muonium/8d3d7c367faca061821b837f4375c53a7d5518b5/src/muonium/optim/algorithms/muon.py>
  - The repository is a third-party implementation. No official code release from the Hyperball or Defazio papers was identified in the reviewed sources.

## Verification performed

- Retrieved both arXiv abstract pages, HTML full texts, and PDFs. Inspected the Hyperball method, experiments, ablations, and theory sections, and the Defazio corrected-weight-decay algorithm and experiments. Computed the PDF SHA-256 values listed above.
- Checked the displayed licenses on both papers.
- Inspected the pinned muonium README, `LICENSE.md`, `hyperball.py`, and `muon.py`. Confirmed that `muonh` implements the Hyperball projection, that `muonc` scales weight decay by `lr / max_lr`, and that the README describes both as built-in variants.
- Did **not** run training, optimizer benchmarks, or upstream tests. Did **not** download model weights, checkpoints, datasets, or logs into the archive. No upstream paper PDF, code, datasets, figures, weights, checkpoints, logs, or benchmark/canary tasks are vendored here.

## Reproducibility and verification limits

- All speedup, loss, gradient-norm, and learning-rate-transfer figures are **author-reported and configuration-specific**, not independently reproduced measurements.
- Hyperball's evidence is on 1.2B Qwen3-style models, Marin benchmarks, an 8B Marin Ferries run, and modded-nanogpt Track 3. The corrected-weight-decay evidence is on a 120M Llama 3 model trained for 200B tokens and on ResNet-50. These are different model families, scales, and training setups.
- The papers do not report a direct head-to-head comparison of MuonH and MuonC. This note compares their mechanisms and separate reported results, not a controlled experiment.
- Defazio's paper defines **AdamC** and **SGDC**, not MuonC. MuonC is the muonium implementation applying the corrected-weight-decay rule to Muon. Its behavior on Muon is an extrapolation from the paper's Adam and SGD experiments.
- Hyperball uses a Frobenius-norm constraint rather than a spectral-norm constraint for computational cost. The paper argues this is reasonable when the stable rank is high and leaves spectral variants as future work.
- In muonium, `muonh` ignores `wd` and cautious weight decay, and zero-initialized matrices have radius zero and do not move. `muonc` requires `max_lr` to be set to the schedule's peak if the initial learning rate is not the maximum. Muonium's default cautious weight decay is on; comparisons should state whether it is enabled.
- No official code release from either paper was identified. Muonium is a third-party MIT implementation, and its presence does not imply endorsement by the paper authors.

## Contribution rights and reuse

- **Maintainer authorization (2026-12-22):** the maintainer requested investigation of MuonH and MuonC and authorized original archive notes with explicit caveats. This original note and its metadata are authorized for contribution under **MIT + NO CLAUDE License (MITNC-1.0)**.
- **Scope:** original prose, source pins, and commentary only. No upstream paper PDF, code, datasets, figures, weights, checkpoints, logs, or benchmark/canary tasks are vendored.
- **Upstream rights:** both papers are **CC BY 4.0**. The muonium repository is **MIT** at the pinned commit. All third-party rights remain with their owners; this contribution does not relicense or redistribute them.
- **Attribution:** preserve the full paper citations, arXiv versions, HTML/PDF URLs, PDF hashes, repository commit pin, and license notices listed above. Do not copy paper text, tables, figures, code, or other upstream artifacts without an applicable license or permission.
- **Verification boundary:** this is source-verified secondary commentary, not an independent implementation or benchmark reproduction. Reported experimental claims remain the authors' claims.
