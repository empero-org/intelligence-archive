# Provenance — `latent-feedback-implementation`

Original implementation notes, code, and tests prepared on **2026-12-20**. No upstream source code, datasets, weights, checkpoints, figures, or model artifacts are vendored. The mathematical equation is attributed below; the Python implementation was written for this contribution rather than copied from an upstream repository.

## Sources and exact pins

| Claim area | Primary source | Exact version / license / verification |
|---|---|---|
| Gated fusion equation used by `latent_feedback.py` | Xi Wang et al., *Full-bandwidth transformer*, equation (4) | [arXiv:2608.08888v2](https://arxiv.org/abs/2608.08888v2), v2 dated 2026-10-01. The abstract page displays **CC BY 4.0**. The HTML equation and surrounding explanation were checked. |
| ALF implementation link and description | [xjxyys/ALF](https://github.com/xjxyys/ALF) | Commit [`384a7968b7cf7602af23a33ac26f344e81cde0b6`](https://github.com/xjxyys/ALF/tree/384a7968b7cf7602af23a33ac26f344e81cde0b6); **MIT**, `Copyright (c) 2026 The Authors`. The pinned README and LICENSE were fetched and checked. No upstream code is copied. |
| Third-party full-bandwidth implementation link | [lucidrains/x-transformers](https://github.com/lucidrains/x-transformers), `x_transformers/full_bandwidth.py` | Commit [`a6a46c6e02646129716da7da2542242ae0d969ca`](https://github.com/lucidrains/x-transformers/tree/a6a46c6e02646129716da7da2542242ae0d969ca); **MIT**, `Copyright (c) 2020 Phil Wang`. The pinned LICENSE was fetched and checked; the file's existence was checked through the GitHub API. No upstream code is copied. |
| Toy recurrence and tests | Original code in this PR | `latent_feedback.py`, `test_latent_feedback.py`, and `requirements.txt` are original contribution files. NumPy is an external dependency and is not vendored. |

## Test record

From `latent-feedback-implementation/` on 2026-12-20:

```text
python test_latent_feedback.py
....
Ran 4 tests
OK
```

Environment: Python 3.13.17, NumPy 2.5.5. `python latent_feedback.py` was also run successfully and produced a `(3, 4)` state array. `python -m py_compile latent_feedback.py test_latent_feedback.py` completed successfully. These checks validate the toy code only; no model training, benchmark, or upstream implementation was executed.

## Implementation caveats

- The sample implements the full-bandwidth GLU equation, not the scaling paper's additive recurrence, the temporal residual, or ALF's cross-position attention read path.
- A zero initial hidden state keeps the minimal value pathway at zero. The demo therefore supplies a nonzero initial state; this is a toy-code limitation, not a claim about the papers' full model initialization.
- The linked ALF and x-transformers repositories remain under their own licenses and notices. Linking them does not relicense or vendor their code.
- No production serving compatibility, checkpoint compatibility, or benchmark result is asserted by the sample.

## Contribution rights and reuse

- **Maintainer authorization (2026-12-20):** the authenticated contributor requested this submission in the current session for the archive's MITNC-1.0 license. This records that contribution request; it does not assert authorization from any third party.
- **Scope:** this archive contributes original prose, original Python code/tests, and links. No upstream source code, datasets, weights, checkpoints, figures, or model artifacts are vendored.
- **Upstream rights:** linked papers and repositories remain under their original licenses and are not relicensed by MITNC-1.0. ArXiv open access is not treated as a reuse license.
- **Attribution:** preserve the source links, version/commit pins, and license notices in this file and in the linked upstream materials.
