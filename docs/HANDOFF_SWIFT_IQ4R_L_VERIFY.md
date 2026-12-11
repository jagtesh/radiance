# Handoff: Speeding up Swift IQ4R-L DFlash2 verification

## Scope

Reduce target verification latency for Swift 1.5 abliterated IQ4R-L-V4 with the rank-32 Pi adapter on the Radeon AI PRO R9700 in LinuxMacan. Use this checkpoint as its own baseline. Keep DFlash2 draft acceptance and changes to tree policy out of the initial optimization. Preserve the integer dot products and verify fixed-seed output after any change.

## Measured baseline

The standalone worker used the Radiance main build on the idle GPU, the Swift serving profile with the manager-only VRAM-block option removed, chained launches enabled, and tree temperature 1.5. The trace confirmed 16 target rows (15 draft nodes plus the anchor). The single-stream benchmark used eight fixed prompts, up to 256 generated tokens each, temperature 1, seed 1, and request-level n-gram lookup disabled. These are short-prompt results.

| Metric | Uninstrumented | AQL stamps sampled every tenth playback |
| --- | ---: | ---: |
| Throughput | 100.5 tok/s | 99.5 tok/s |
| Decode step | 40.67 ms | 41.09 ms |
| Tokens per step | 4.088 | 4.088 |
| Draft proposal acceptance | 20.7% (1,553 / 7,515) | 20.7% (1,553 / 7,515) |
| Generated tokens | 2,048 | 2,048 |
| Output hash | `3af00e9aa8d3` | `3af00e9aa8d3` |

The 1,042-dispatch target verification pass spanned 37.95 ms across 50 complete samples, with 35.46 ms GPU busy time and 2.48 ms between dispatches. The two drafter passes spanned about 3.06 ms and 0.30 ms. The largest verification kernel variant was the 5-bit-code `iqr_m16_kernel` specialization at 18.08 ms summed dispatch time per pass. The next two variants in the same family accounted for another 5.69 and 3.21 ms. The fused recurrent tree kernel accounted for 2.63 ms and the two largest LoRA kernels for about 4.49 ms combined. Summed kernel timings can overlap and should not be treated as additive wall time.

The test temporarily stopped Radiance Manager to get exclusive GPU access. The manager was restored and the benchmark port was confirmed closed. No code or production configuration changes were made during the profile.

## What the GEMM computes

The 16-row kernel reads packed trellis codes and decodes them to signed INT8 weight values. It multiplies these by signed INT8 activations with integer matrix instructions and accumulates products in INT32. It then applies quantization scales with FP32 arithmetic and writes BF16 outputs. Packed code width describes how weights are stored. The physical multiply is INT8 by INT8.

AMD rates the R9700 at 383 TOPS for dense INT8 matrix math and 766 TOPS for dense INT4 matrix math. The 640 GB/s peak memory bandwidth is a separate limit. The working hypothesis for this investigation is that the compute path, including weight unpacking, is the opportunity. The trace identifies the hot kernel but does not isolate cycles spent on matrix instructions, unpacking, or memory stalls. The observed similar cost for seven versus fifteen draft nodes is consistent with eight versus sixteen target rows sharing a 16-row tile. Verify the instruction path at fixed 8- and 16-row shapes before treating that explanation as established.

[AMD Radeon AI PRO R9700 specifications](https://www.amd.com/en/products/graphics/workstations/radeon-ai-pro/ai-9000-series/amd-radeon-ai-pro-r9700.html)

## Proposed idea: Exact INT8 dot products using INT4

The idea from the discussion is to split both INT8 operands into high and low nibbles, reconstruct the same dot product, then look for ways to combine or eliminate partial products without losing fidelity.

For each signed INT8 value, write `x = 16*h + l`, where `h` is the sign-extended high nibble in [-8, 7] and `l` is the unsigned low nibble in [0, 15]. For weight and activation dot products, expand this as:

```text
dot(w, a) =
    dot(w_lo, a_lo)
  + 16 * (dot(w_hi, a_lo) + dot(w_lo, a_hi))
  + 256 * dot(w_hi, a_hi)
```

If using only signed INT4 instructions, center the low nibble with `s = l - 8`. Compute the four signed products using `s` in place of `l`, then add `8 * (sum(w) + sum(a)) - 64 * K` for a dot product of length `K`. Compute the corrections at the original scaling boundaries and use sufficiently wide intermediates. Preserve the existing floating-point scaling and reduction order where bit-for-bit output is required.

Four dense INT4 products at twice the peak throughput give roughly twice the ideal matrix compute time of one INT8 product, before unpacking, activation splitting, signedness corrections, and recombination. This is a correctness reference. The opportunity is to eliminate work exactly or fold it into work the kernel already does. A stored four- or five-bit trellis code does not imply that its decoded value fits in signed INT4.

## Suggested experiments

1. Inspect the dominant 5-bit specialization and its actual instruction mix at fixed 8- and 16-row shapes. Separate matrix instruction issue and utilization from trellis decoding, data movement, and scaling. Reuse the same tile shapes and scaling boundaries in the microbenchmark.
2. Measure what fraction of **whole kernel-sized blocks** have decoded values in [-8, 7], or have a constant high component that can be folded into row or column sums. Sample representative activation blocks separately. Record the layer, tensor shape, hit rate, and cost of classifying blocks. An entire operand block fitting signed INT4 can reduce the naive expansion to two products. Both fitting can reduce it to one.
3. Build a small exact-reference experiment for the hottest shape if the distributions or instruction mix suggest a plausible win. Check every signed byte pair and randomized dot products against INT8, including extrema, scaling boundaries, and tails. Reuse weight decomposition across verification rows and activation decomposition across output tiles where the layout permits. Compare kernel time inclusive of preparation and recombination.
4. If a prototype wins, rerun the same Swift checkpoint and Pi settings with stamps off for throughput and on for attribution. Report verification time, decode step time, tokens per step, and output hashes. Also check a representative longer context before generalizing the short-prompt result.

## Reproduction pointers

- [Swift benchmark harness](../experiments/swift-iq4r/meas.sh) and [fixed-prompt driver](../experiments/inkling-kernels/measure_steps.py)
- [Previous Swift profiling work](../experiments/swift-iq4r/README.md) and [Swift IQ4R-L benchmark results](../results/swift-iq4r-l/README.md)
- [AQL trace analysis](../scripts/stampgaps.py) and [IQ4R GEMM implementation](../libr4d/r4d_gemm_iqr.hip)
- Raw run on LinuxMacan: `/tmp/swift-iq4rl-verify.zHnCZQ/`, including the copied config, logs, throughput outputs, and raw trace. Treat the temporary directory as disposable. Use `scripts/stampgaps.py` for this trace format. The older Swift `stamps.py` grouped repeated samples together and produced invalid per-pass spans on this run.
