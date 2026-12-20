# Frontier Serving Economics — Memory, Topology, and the Prefill/Decode Split

*Archive note: original synthesis for the Intelligence Archive,
2026-12-20. No upstream code is vendored; see `PROVENANCE.md`.
Figures marked [calculation] are derived arithmetic, not measured
benchmarks; [marketing] figures are vendor/projected claims.*

## The memory hierarchy at 2T scale

| Weights | BF16 | FP8 | FP4 |
|---|---|---|---|
| 2T parameters | 4.0 TB | 2.0 TB | 1.0 TB |

An H100 SXM has 80 GB HBM (3.35 TB/s, NVLink 900 GB/s); a GB200
NVL72 has 36 superchips (72 GPUs), 13.4 TB HBM3E, 576 TB/s
aggregate, 130 TB/s NVLink. A 2T model fits neither an 8-GPU node
(640 GB) nor a single GPU — NVLink-domain sharding is mandatory.
**No primary source publishes a verified 2T serving benchmark.**

KV cache grows as `2 · layers · KV-heads · head_dim · bytes` per
token. Worked example (80 layers, 8 KV heads, dim 128, BF16):
0.31 MiB/token → ~42 GB/request at 128K context; batch 32 × 8K
≈ 86 GB. Pre-paged systems used only 20.4–38.2% of allocated KV
memory; PagedAttention (block 16) reached 96.3% utilisation and
2–4× throughput at equal latency. DeepSeek-V2's MLA cut KV by
93.3% and raised max generation throughput 5.76× vs. DeepSeek
67B.

## Offloading: when it helps, when it hurts

- **Weight offload** (FlexGen, OPT-175B on a 16 GB T4 + 208 GB
  DRAM + 1.5 TB SSD): 1 tok/s, up to 100× vs. baselines — but only
  for latency-insensitive batch jobs. SSD ≈ 2 GB/s vs. HBM
  3.35 TB/s makes it unusable interactively.
- **KV offload** (LMCache, Mooncake): weights stay in HBM. Helps
  on prefix-hit workloads (LMCache claims up to 15× throughput,
  ≥2× lower latency — vendor-affiliated, best-case; Mooncake:
  +75% requests in production, 525% simulated). Hurts when there
  is no prefix reuse, on small transfers (LMCache: 64 KB at
  4 GB/s; saturates only ≥ 16 MB at 49 GB/s), when same-stream
  transfers stall compute, and when context truncation halves
  the hit ratio.

## Hardware topology

- NVLink 4: 900 GB/s/GPU, 8-GPU domain; NVLink 5: 1.8 TB/s/GPU,
  130 TB/s NVL72; NVLink 6: 3.6 TB/s/GPU, 260 TB/s (preliminary).
- Scale-out: Quantum-X800 InfiniBand 800 Gb/s/port, up to
  1.6 Tb/s/GPU. RoCE bandwidth was not verified.
- TP needs an all-reduce per layer → keep it inside the NVLink
  domain (DeepSeek-V3: TP4 only). EP needs all-to-all; V3's
  compute:communication ≈ 1:1, mitigated by DualPipe overlap.
  Crossing a domain boundary with TP is the classic cost trap.

## Prefill vs. decode

Prefill processes the whole prompt in parallel — large GEMMs,
compute-bound. Decode emits one token per request per step,
reading all weights and the growing KV cache for ~1 token of
math — memory-bandwidth-bound (GEMV-like, ≈ 2 FLOPs/byte at
batch 1). Hence batching and FP8 directly cut time-per-output-
token; at 128K+ context, KV bandwidth can exceed the weight term.

## Batching, TTFT, TPOT, and goodput

TTFT is prefill-dominated; TPOT is decode-dominated; **goodput**
is throughput meeting SLO. Chunked prefill bounds the 28.3×
time-between-tokens blow-up of naive hybrid batching (Sarathi);
decode throughput up to 10× (LLaMA-13B). Disaggregation:
DistServe up to 7.4× request rate / 12.6× tighter SLOs; Splitwise
1.4× throughput at 20% lower cost — at the cost of KV transfer
and a second GPU pool. All gains move along the
throughput–latency frontier; none is free.

## FP8 vs. BF16 (≠ heavy quantization)

FP8 (E4M3 ±448; E5M2 ±57,344) is a hardware compute format:
half BF16's bytes, 2× H100 tensor-core FLOPS, needing per-group
scaling + FP32 accumulation (DeepSeek-V3). W8A8 (SmoothQuant):
1.56×, 2× memory saving. **4-bit W4A16 (GPTQ, AWQ)** is a
*storage* format — activations stay FP16, gains are memory-load
only (GPTQ 3.25× A100 / 4.5× A6000; AWQ 3–4× on edge), with
higher calibration/accuracy risk. FP4 quality claims are
vendor-only.

## Published numbers (primary sources, 2026-12-20)

| Source | Figure |
|---|---|
| DeepSeek API pricing | Flash $0.15 in / $0.60 out per 1M (off-peak; peak 2×); cache-hit $0.003. V4-Pro $0.66/$1.98, cache-hit $0.022 |
| Anthropic pricing | Sonnet 5.5 $2/$10; Opus 5.5 $4/$20; Haiku 5.5 $0.10/$0.50 (≤100K prompt); cache hits 20–50× cheaper |
| NVIDIA FAQ citing SemiAnalysis InferenceX (Apr 2026) | H100 $0.09/1M @ 66 TPS/user; B200 $0.02/1M @ 55 TPS/user (GPT-OSS-120B) — config-specific, **not** 2T |

Marketing-only flags: NVIDIA "30×" H100/GB200 inference, "25×
energy", GB300 "50×" (projected, footnoted); FP4 quality;
LMCache/Mooncake self-reported gains. The DeepSeek-V3 figure
2.788M H800-hours is a *training* cost, often misquoted as
inference.

## Unresolved

RoCE bandwidth, AMD MI300X specs, current vLLM/TensorRT-LLM
KV-offload docs, and any verified 2T serving tokens/sec at
production SLOs.
