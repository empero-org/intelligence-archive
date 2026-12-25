# FlashAttention and Its Training Backward Pass

*Original synthesis for the Intelligence Archive, 2026-12-24. No upstream code, weights, datasets, or model artifacts are vendored. Every quantitative result below is reported by the cited source; this archive did not reproduce it. See [PROVENANCE.md](PROVENANCE.md) for exact pins, licenses, and verification limits.*

The `pretrain-index` edge graph cites the technique id `flash-attention-training-backward` 11 times, but the upstream entry with that id was excluded from the mirror and later re-included after local correction at [`flash-attention-training-backward.md`](../pretrain-index/systems/memory-activation-kernels/flash-attention-training-backward.md). This note is original coverage of the subject under that id: IO-aware exact attention and, in particular, how its backward pass works during training.

The forward pass of FlashAttention is widely known; the training backward pass is where the memory savings are actually realized and where most implementation surprises live. Related archive material: [kernel optimization](../kernel-optimization/README.md), [kernel benchmarking](../kernel-benchmarking/README.md), [kernel profiling and debugging](../kernel-profiling-debugging/README.md), [sparse attention](../sparse-attention/README.md), and the mirror entries on [flex attention and regional compile](../pretrain-index/systems/memory-activation-kernels/flex-attention-and-regional-compile.md), [selective activation checkpointing](../pretrain-index/systems/memory-activation-kernels/selective-activation-checkpointing.md), [fused transformer block kernels (Liger)](../pretrain-index/systems/memory-activation-kernels/fused-transformer-block-kernels-liger.md), and [Triton tile compiler kernel co-design](../pretrain-index/systems/memory-activation-kernels/triton-tile-compiler-kernel-codesign.md).

## 1. The forward pass in one paragraph

Standard attention materializes `S = Q K^T` and `P = softmax(S)` in GPU high-bandwidth memory, so its memory is quadratic in sequence length. FlashAttention (Dao et al., 2022) splits `Q`, `K`, and `V` into tiles that fit in on-chip SRAM, computes the softmax incrementally with a running maximum and running sum (online softmax), and never writes the full attention matrix to memory. The paper's argument is about IO: fewer reads and writes between HBM and SRAM, with an IO-complexity analysis showing the scheme is optimal for a range of SRAM sizes. It is exact attention, not an approximation, and it extends to block-sparse attention.

## 2. What the backward pass saves and recomputes

The backward pass needs `S` and `P` to compute gradients with respect to `Q`, `K`, and `V`. Storing them is the `O(N^2)` cost that the forward pass avoided. FlashAttention avoids it by saving only:

- the output `O`, and
- the softmax normalization statistics, the row maximum `m` and row sum `l`, from the forward pass,

and then recomputing `S` and `P` from blocks of `Q`, `K`, and `V` on-chip during the backward pass. The paper states that this recomputation is faster than reading the intermediate attention matrix back from HBM, and that the algorithm uses memory linear in sequence length despite the extra FLOPs.

In the standard formulation of the backward kernel, the row-wise quantity `D_i = sum_j P_ij dP_ij = <dO_i, O_i>` is computed from the saved output and the incoming gradient, and the gradient blocks for `dQ`, `dK`, and `dV` are accumulated as the kernel sweeps over tiles. The practical consequences for training code are:

- **Activation memory is linear, not quadratic, in sequence length.** This is what makes long-context training feasible without gradient checkpointing the attention matrix itself.
- **Recomputation costs FLOPs.** The training step does more arithmetic than a naive backward over stored `P`; the win comes from avoided memory traffic. On hardware where the arithmetic is the bottleneck rather than memory bandwidth, the trade can reverse.
- **The saved statistics are part of the checkpoint of the forward pass.** Any fused kernel that replaces the forward pass must also produce compatible `m`, `l`, and `O` for the backward, or the backward kernel must be replaced with it.

## 3. The family and what each version changed

| Version | Pin | Reported contribution (author-reported) |
|---|---|---|
| FlashAttention | Dao et al., 2022, arXiv:2205.14135 | IO-aware tiling, online softmax, recomputation in the backward from `O` and `(m, l)`, block-sparse extension; 15% end-to-end wall-clock speedup on BERT-large (sequence length 512), 3x on GPT-2 (1K), 2.4x on long-range arena (1K to 4K); 0.7 better perplexity on GPT-2 and 6.4 points on long-document classification; Path-X (16K) 61.4% and Path-256 (64K) 63.1% accuracy |
| FlashAttention-2 | Dao, 2023, arXiv:2307.08691 | Work partitioning: fewer non-matmul FLOPs, parallelism across thread blocks even within one head, warp-level work distribution to cut shared-memory communication; about 2x faster than FlashAttention, reaching 50% to 73% of theoretical maximum FLOPs/s on A100 and up to 225 TFLOPs/s per A100 (72% model FLOPs utilization) in end-to-end GPT-style training |
| FlashAttention-3 | Shah et al., 2024, arXiv:2407.08608 | Hopper-specific: warp specialization to overlap computation and data movement, interleaved block-wise matmul and softmax, block quantization and incoherent processing for FP8; 1.5x to 2.0x speedup on H100, FP16 up to 740 TFLOPs/s (75% utilization), FP8 close to 1.2 PFLOPs/s; FP8 FlashAttention-3 reported with 2.6x lower numerical error than a baseline FP8 attention. The paper reports FlashAttention-2 at 35% utilization on H100 |

## 4. Implementation pitfalls

- **Nondeterministic gradients from atomics.** Backward kernels that accumulate `dQ` with atomic adds produce different results run to run. Many implementations offer a deterministic backward path that is slower; training pipelines that need bitwise reproducibility must select it.
- **Head-dimension and dtype coverage varies by kernel version and backend.** The tiling is specialized for particular head dimensions and dtypes, and support differs between the CUDA and other backends. Check the actual shape against the backend's supported list before assuming a kernel will be used; a silent fallback to a naive implementation shows up as a slowdown, not an error.
- **Additive attention biases are not universally supported.** Relative position biases, ALiBi-style slopes, and arbitrary masks may not be available in every kernel or dtype. A model that adds a bias tensor to the logits may silently run a slower path.
- **Causal and variable-length masks must match between forward and backward.** Packed sequences need the same document boundaries in the mask for both passes; a forward mask that differs from the backward mask produces wrong gradients while the forward output looks fine. See [document packing and intra-document masking](../pretrain-index/data/data-mixing-curriculum/document-packing-intra-doc-masking.md).
- **FP32 accumulation and softmax statistics.** Online softmax keeps a running maximum and sum; accumulating them in reduced precision loses accuracy on long rows. FP8 attention needs explicit scaling and, in the FlashAttention-3 report, incoherent processing to limit error; see [FP8 blockwise training](../pretrain-index/precision/low-precision-training/fp8-blockwise-training.md).
- **Recomputation and activation checkpointing stack.** The attention backward already recomputes; adding activation checkpointing on top of the same layers can double the recomputation cost. Decide which layers are checkpointed with the attention kernel's own recomputation in mind; see [selective activation checkpointing](../pretrain-index/systems/memory-activation-kernels/selective-activation-checkpointing.md).
- **Speedup claims are hardware- and shape-specific.** The reported percentages come from A100 and H100 runs at stated head dimensions and dtypes, measured in stated ways. Treat any speedup number without its hardware, shape, dtype, and timing boundary as unverified; see [kernel benchmarking](../kernel-benchmarking/README.md).
- **Correctness check before performance work.** Compare output and all three gradients against a naive FP32 attention on small shapes, including rows with large logit ranges and fully masked rows, before trusting a fused kernel in a training loop.

## 5. What this note does not establish

- No kernel was run, profiled, or benchmarked for this note; all performance numbers are author-reported from the cited versions.
- The backward algorithm description is a summary of the published FlashAttention formulation; it does not cover every fused attention implementation in use, and some libraries change the saved quantities or the accumulation order.
- The reported speedups do not transfer automatically across GPUs, head dimensions, sequence lengths, or batch sizes, and the archive has no independent measurement of them.
- The note does not compare FlashAttention against approximate attention methods; exactness is part of the definition of the family covered here.

## 6. Related archive notes

- [Sparse attention](../sparse-attention/README.md): block-sparse and learned-support designs, including the block-sparse extension introduced with FlashAttention.
- [Kernel optimization](../kernel-optimization/README.md), [kernel benchmarking](../kernel-benchmarking/README.md), [kernel profiling and debugging](../kernel-profiling-debugging/README.md): how to measure and debug a kernel change.
- [Inference systems](../inference-systems/README.md): how attention kernels and KV-cache layout interact at serving time.
- [State-space models](../state-space-models/README.md) and [linear attention foundations](../linear-attention-foundations/README.md): subquadratic alternatives that avoid the quadratic attention kernel.
- Mirror entries: [flex attention and regional compile](../pretrain-index/systems/memory-activation-kernels/flex-attention-and-regional-compile.md), [selective activation checkpointing](../pretrain-index/systems/memory-activation-kernels/selective-activation-checkpointing.md), [fused transformer block kernels (Liger)](../pretrain-index/systems/memory-activation-kernels/fused-transformer-block-kernels-liger.md), [Triton tile compiler kernel co-design](../pretrain-index/systems/memory-activation-kernels/triton-tile-compiler-kernel-codesign.md), [context parallelism](../pretrain-index/systems/parallelism-communication/context-parallelism-ring-ulysses.md), [FP8 blockwise training](../pretrain-index/precision/low-precision-training/fp8-blockwise-training.md).

## References

- Tri Dao, Daniel Y. Fu, Stefano Ermon, Atri Rudra, Christopher Ré. *FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness.* arXiv:2205.14135v2 (2022). License: arXiv non-exclusive distribution.
- Tri Dao. *FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning.* arXiv:2307.08691v1 (2023). License: arXiv non-exclusive distribution.
- Jay Shah, Ganesh Bikshandi, Ying Zhang, Vijay Thakkar, Pradeep Ramani, Tri Dao. *FlashAttention-3: Fast and Accurate Attention with Asynchrony and Low-precision.* arXiv:2407.08608v2 (2024). License: CC BY 4.0.
