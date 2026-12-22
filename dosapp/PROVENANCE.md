# Provenance — DoSA++

## Source and exact pins

- **Report:** Taosong Fang, Zhixin Pan, and Fanxu Meng, *DoSA++: One Query, One Scan for Sparse Attention*, alphaXiv technical report, **22 December 2026**, version `2612.dosa-plus-plus-sparse-attentionv1`.
  - Versioned abstract: <https://www.alphaxiv.org/abs/2612.dosa-plus-plus-sparse-attentionv1>
  - Versioned PDF: <https://www.alphaxiv.org/abs/2612.dosa-plus-plus-sparse-attentionv1.pdf>
  - PDF: 16 pages; SHA-256 `72bc1cbd0b4d5e614f0ad785218d2a591fec0d9324f0ea55d742a9e8de88e0ae`.
  - The v1 page is labeled **"alphaXiv non-exclusive"** and links to the [submission policy](https://www.alphaxiv.org/docs/submission-policy#license). That policy states authors retain copyright and grant alphaXiv a non-exclusive, perpetual, irrevocable license to host, distribute, and preserve the paper. No Creative Commons license was identified in the reviewed v1 page or PDF.
- **Discovery post:** X post by **Fleet Snowfluff (@aemeathllm)**, created **2026-12-22 11:46:04 UTC**: <https://x.com/aemeathllm/status/2135341095882264950>. Retrieved through the FxTwitter API: <https://api.fxtwitter.com/aemeathllm/status/2135341095882264950>. This is a secondary discovery pointer only; no post text or images are reproduced.
- **Repositories:**
  - `llm-sys/flash-indexer`, inspected revision `8d8de537611bc80939d4be08b639805a6e6fc566`. Raw README: <https://raw.githubusercontent.com/llm-sys/flash-indexer/8d8de537611bc80939d4be08b639805a6e6fc566/README.md>. GitHub license detection is null; the pinned root contents include `README.md`, `dosa_report.pdf`, and `dosapp_report.pdf`, but no root `LICENSE` file. The README points to `dosapp-artifact` for implementation and benchmarks.
  - `llm-sys/dosapp-artifact`, inspected revision `ce16136c8592068f9dcd8fcbead2560ad3ebea8c`. Raw README: <https://raw.githubusercontent.com/llm-sys/dosapp-artifact/ce16136c8592068f9dcd8fcbead2560ad3ebea8c/README.md>; raw setup: <https://raw.githubusercontent.com/llm-sys/dosapp-artifact/ce16136c8592068f9dcd8fcbead2560ad3ebea8c/SETUP.md>. GitHub license detection is null; the pinned root contents include implementation and benchmark directories but no root `LICENSE` file. Repository links are mutable; claims use this inspected revision rather than an unpinned later `main`.

## Verification performed

- Retrieved the X post through the FxTwitter API and inspected its text and outbound links. Did not reproduce the post or its images.
- Retrieved the alphaXiv v1 abstract and PDF and inspected the abstract, method, experiments, discussion, and reproducibility section. Computed the PDF SHA-256 listed above.
- Inspected GitHub repository metadata and raw README/SETUP files at the pinned revisions. Checked root contents and GitHub license detection; no root `LICENSE` file or repository-wide license was identified at the inspected revisions.
- Did **not** run GPU benchmarks, upstream tests, training, or inference. Did **not** download model weights, checkpoints, datasets, or result CSVs into the archive. No upstream report PDF, post text/images, code, datasets, figures, weights, checkpoints, logs, or benchmark/canary tasks are vendored here.

## Reproducibility and verification limits

- All speed and recall figures are **author-reported and configuration-specific**, not independently reproduced measurements.
- Full-indexer speedup, single-GPU kernel speedup, and end-to-end TTFT/prefill speedup are different metrics and must not be conflated.
- Set recall measures recovery of native DSA top-K keys; mass recall measures captured attention weight; downstream accuracy is a separate outcome. The X post's recall claim is not a supported single cross-benchmark mean.
- The method still scans every visible key for every query, so total scan work grows quadratically with prompt length. A true top-K key that no query proposes cannot be recovered; neighbor sharing does not guarantee exact selection.
- Downstream results are mixed. For example, the report gives dots3-note Preview LongBench v2 as **49.30 versus 49.86 for HiSA**.
- The artifact documents a multi-node CUDA environment with specific SGLang, PyTorch, FlashInfer, and kernel versions, local model/tokenizer checkpoints, and external datasets/harnesses. Its requirements are not a fully locked environment, and some input revisions are not pinned. No end-to-end reproduction was attempted.
- The report and repositories have unresolved rights. No open reuse license is inferred from public accessibility, and no upstream artifacts are vendored.

## Contribution rights and reuse

- **Maintainer authorization (2026-12-22):** the maintainer requested research and PRs for the linked posts and explicitly approved proceeding with both using original summaries and explicit unresolved-rights caveats. This original note and its metadata are authorized for contribution under **MIT + NO CLAUDE License (MITNC-1.0)**.
- **Scope:** original prose, source pins, and commentary only. No upstream report PDF, post text/images, code, datasets, figures, weights, checkpoints, logs, or benchmark/canary tasks are vendored.
- **Upstream rights:** the alphaXiv v1 report is labeled non-exclusive, and no Creative Commons license was identified in the reviewed v1 page or PDF. The `flash-indexer` and `dosapp-artifact` repositories had no detected repository license or root `LICENSE` file at the inspected revisions. All third-party rights remain with their owners; this contribution does not relicense or redistribute them.
- **Attribution:** preserve the full report citation, versioned URLs, PDF hash, repository commit pins, post URL, and all license caveats listed above. Do not copy report text, tables, figures, code, or other upstream artifacts without an applicable license or permission.
- **Verification boundary:** this is source-verified secondary commentary, not an independent implementation or benchmark reproduction. Reported experimental claims remain the authors' claims.
