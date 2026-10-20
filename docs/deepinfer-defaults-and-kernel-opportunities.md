# Default optimizations and next kernel work

## Enabled configuration

Latest draft snapshots live in GPU memory; compatible requests use device-resident proposals; sampler temperature/mask fusion is automatic; MXFP4 gate/up–SiLU–FP8 fusion is now the default for compatible target and DFlash MLPs. Existing tensor, TP, batch and sampler compatibility requirements remain necessary for correctness. MXFP4 folding covers up to eight token rows on the tested C1/TP1 route; this does not mean eight simultaneous conversations. Other shapes retain their existing kernels.

The dual-accumulator MXFP4 alternative remains available for research, but the measured faster implementation is the default. Enabling mutually exclusive implementations simultaneously is not meaningful. Legacy experiment switches provide diagnostic ablations; no enable flag is required. Native tracing is compiled out by default and unconditionally out in Release; diagnostic builds can explicitly enable it. Whole-loop GPU replay and the kernel opportunities below are not implemented.

## Measured cumulative outcome

[Full cumulative measurements](../experiments/deepinfer/results/cumulative-defaults/README.md) compare the frozen original build against current defaults and current plus the MXFP4 fusion now promoted. Two fixed approximately 8K inputs alternate serially, six requests per case, 128 output tokens, temperature 0.6. These are repeated inputs, not growing chat histories. The already completed reverse-order data are preserved; no further repeats were required. The reusable matrix now explicitly disables MXFP4 fusion for the historical `current` ablation, because fusion is enabled by default in new builds; recorded measurements retain the original invocation environment.

| Original → combined defaults | Original TPS | Combined TPS | Change |
|---|---:|---:|---:|
| All requests, including cold | 53.548 | 65.297 | +21.94% |
| Warm repeated inputs | 71.363 | 111.621 | +56.41% |
| Cold inputs | 35.716 | 35.681 | -0.10% |

Warm median TTFT fell from 677.2 to 44.7 ms. Cached tokens per warm input increased from 6,144 to 8,192. Most of the end-to-end gain is avoided prefix work; generation throughput increased 1.30% across all requests. All 36 requests succeeded, with exact tokens and prompt hashes across every paired comparison. These exploratory results establish this workload, not a universal speedup or concurrency capacity.

[Expanded MXFP4 measurements](../experiments/deepinfer/results/mxfp4-expanded/README.md): full target+drafter fusion improved generation TPS 0.41% and total request TPS 0.35% on the separate 2K-input/1K-output workload. The cumulative workload measured +0.74% generation and +0.41% total relative to the other defaults. The dual variant measured -0.04% generation and -0.09% total on the expanded workload, so it is not the default. These percentages must not be added to cumulative gains.

Native validation passed 9,936 exact code/scale/down-output comparisons over 64 target and five drafter weight layers, all row counts 1–8. Diagnostic traces verified 296 removed dispatches over four selected steps. Native M=8 gate/up-through-down time improved approximately 1.5%, a component gain. The dual implementation uses 141 VGPR versus 121 in the selected fused implementation; static metadata does not establish an occupancy bottleneck. Adaptive selection by actual row shape, active concurrency and ComfyUI co-residency is possible if future measurements identify a winner in each regime; max stream capacity alone is not a dispatch criterion.

[Deployment evidence](../experiments/deepinfer/results/final-defaults-production/deployment.json) records the final binaries, native regression checks, cold/warm token parity and grammar smoke results. Earlier deployment evidence is preserved separately. The final promotion changes the architecture default; the measured fusion kernel is unchanged.

## Next optimized kernels, in priority order

The [four-step native trace attribution](../experiments/deepinfer/results/device-proposals/kernel-attribution.md) provides the ranking below. Family times overlap and are diagnostic; they are not additive percentages of recoverable wall time. Every candidate should first pass a real-weight, exact-shape test, then one uninstrumented serving comparison. Test serial and realistic 2–4-conversation workloads separately, without assuming eight streams fit the card.

1. **MXFP4 down and remaining projection GEMMs.** MXFP4 kernels account for about 99.7 ms of independent interval union in the selected trace; the current fusion changes only gate/up activation handling. Specialize decode tiles, split-K reduction, packed-weight/scale loading and prefetch for the actual M=1–8 shapes. Start with down projections and the dominant existing decode variant. Preserve reference corrections and accumulation/quantization boundaries. Measure the complete down/reduction/residual chain: faster partial GEMMs can lose through extra reduction traffic or launch costs. This is the largest measured kernel family and the strongest first investigation.

2. **FP8 output head and selective epilogues.** The LM-head family contributes about 8.4 ms in four calls. The active custom recipe stores `output.weight` as E4M3 block-128 FP8 with BF16 scales, not BF16; the architecture's BF16 default is only a fallback when inspecting an unspecified checkpoint. The existing implementation already uses WMMA for multi-row verification. Investigate reuse of the duplicated per-128-row scales and alignment of the physical weight-row stride, preserving exact arithmetic. Greedy argmax epilogues need separate sampler contracts; stochastic sampling, grammar and logprobs retain their full-distribution requirements. See [the recipe audit](swift-recipes-audit.md) for actual tensor encodings and quality-affecting alternatives.

3. **Small BF16 side projections.** Other BF16 GEMMs contribute about 17.3 ms. Inspect each shape before specializing; GDN a/b are a small BF16 projection alongside quantized large projections. Fuse the two BF16 outputs or their postprocessing where compatible, and evaluate a dedicated small-M/vector kernel. The FP8 architecture already combines compatible quantized projection weights: do not count that as new work, and do not concatenate BF16 weights with FP8 codes without a mixed-format operator.

4. **GDN recurrent-state update and speculative state movement.** Recurrent updates contribute about 6.6 ms over 192 calls. Optimize state tiling, vectorized accesses and per-token reuse across the speculative block, while preserving accepted-prefix checkpoints and rollback. The decode path already folds gated normalization and activation quantization into its epilogue, and supports convolution/recurrent fusion; the next opportunity is state access and intermediate traffic, not simply fusing those existing epilogues again. Compare state bytes and complete update time; validate continuation after rejection, cache restore and multiple conversations.

5. **Selected-row final normalization/gather and residual-to-quant boundaries.** Final RMSNorm then gather precede the output head in `arch/qwen35_fp8/qwen35_fp8.cpp`. Investigate normalizing only selected output rows, or fusing gather with normalization, when all consumers permit it. Inspect shared drafter consumers first. Down-projection epilogues may also absorb a residual write/read, but the next block already folds several residual/norm/quant operations; only optimize boundaries that still exist in the issued graph. These are smaller opportunities than the matrix kernels.

Higher register usage can be worthwhile in serial execution and harmful under co-residency, but that remains a per-kernel measurement question. The current dual kernel has not earned a serial preference. Remaining matrix/head/state work can plausibly accumulate into a meaningful gain; this report does not assign an unmeasured percentage to it.
