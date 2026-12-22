# DoSA++: one-query, one-scan sparse attention

This is an original secondary research note about *DoSA++: One Query, One Scan for Sparse Attention* by Taosong Fang, Zhixin Pan, and Fanxu Meng (alphaXiv technical report, 22 December 2026). It also records a related X post as a discovery pointer only. It is not an independent implementation, benchmark reproduction, or redistribution of the report. See [PROVENANCE.md](PROVENANCE.md) for exact pins and rights limitations.

## Primary sources

- **Report:** [alphaXiv v1 abstract](https://www.alphaxiv.org/abs/2612.dosa-plus-plus-sparse-attentionv1) and [versioned PDF](https://www.alphaxiv.org/abs/2612.dosa-plus-plus-sparse-attentionv1.pdf). Authors: Taosong Fang, Zhixin Pan, and Fanxu Meng.
- **Discovery pointer:** [X post](https://x.com/aemeathllm/status/2135341095882264950) by Fleet Snowfluff (@aemeathllm), 22 December 2026; retrieved through the FxTwitter API. The post is not primary evidence, and no post text or images are reproduced here.
- **Code/artifact links:** [flash-indexer](https://github.com/llm-sys/flash-indexer) and [dosapp-artifact](https://github.com/llm-sys/dosapp-artifact), with revisions recorded in [PROVENANCE.md](PROVENANCE.md).

## Method in brief

DoSA++ is a training-free approximate indexer for DeepSeek Sparse Attention (DSA). It folds multi-head indexer scoring into a single screening direction using head-activation frequencies estimated from high-scoring probe keys. Four neighboring queries use global and local predictors, share candidate proposals, and rerank shared candidates with their original multi-head scores. The design aims to reduce indexing work without retraining the model.

## Author-reported results

All numerical results below are author-reported and were not independently reproduced for this note.

- At 1M tokens, full-indexer speedups over native DSA are reported as **14.17× on GLM-5.2**, **15.33× on dots3-note Preview**, and **17.50× on DeepSeek-V3.2**.
- On DeepSeek-V3.2 at 1M, TTFT is reported as **470.65 s → 77.97 s** (about **6.04×**); other models report **2.72×** and **4.15×** end-to-end prefill speedups. The headline measurement is median TTFT on uncached prompts with eight GPUs across two nodes and default 16K prefill chunks.
- The report gives mean set recall of native top-K keys ranging from **99.48% to 99.92%** across models on RULER. Its abstract separately says recall exceeds **99.5%** on RULER, LongBench v2, and SWE-bench Verified. The X post's recall claim is not a supported single cross-benchmark mean; set recall and mass recall are different metrics.
- Downstream outcomes are mixed. For example, dots3-note Preview LongBench v2 is reported as **49.30 versus 49.86 for HiSA**, despite higher retrieval fidelity.

## Critical reading and limitations

- The method still scans every visible key for every query; total scan work grows **quadratically with prompt length**. It reduces work per key and gathers, not the need to inspect the prefix.
- Selection is approximate. A true top-K key that no query proposes cannot be recovered; neighbor sharing can recover some misses but does not guarantee exact DSA selection.
- The post's no-retraining claim means the indexer is training-free at inference; it still uses probe-based calibration/fitting and original-score reranking.
- The report's speedups are configuration-specific and should not be read as universal or end-to-end speedups for every model and hardware setup.
- No GPU benchmarks or upstream tests were run for this note; no model weights, checkpoints, datasets, report figures, or code were vendored.

## Rights and reproduction boundary

The alphaXiv v1 page is labeled **"alphaXiv non-exclusive"** and links to a submission policy stating that authors retain copyright and grant alphaXiv a non-exclusive license to host, distribute, and preserve the paper. No Creative Commons license was identified in the reviewed v1 page or PDF. The linked `flash-indexer` and `dosapp-artifact` repositories had no root `LICENSE` file or GitHub-detected repository license at the inspected revisions. This note is original commentary with attributed claims and outbound links only; it does not relicense the report, code, data, figures, or other third-party material. See [PROVENANCE.md](PROVENANCE.md) for exact revisions and unresolved-rights details.

## Attribution

Cite Taosong Fang, Zhixin Pan, and Fanxu Meng, *DoSA++: One Query, One Scan for Sparse Attention*, alphaXiv technical report, 22 December 2026, version `2612.dosa-plus-plus-sparse-attentionv1`. Preserve the report, repository, and post links and all license caveats in [PROVENANCE.md](PROVENANCE.md).
