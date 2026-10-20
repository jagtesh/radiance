# Compiled MXFP4 kernel resources

Source: compiled gfx1201 offload objects in `build-deepinfer`; LLVM AMDGPU metadata. No GPU execution, rebuild, occupancy calculation or performance counters. Object/code-object hashes and all52 template records are in `kernel-resources.json`.

| Variant | VGPR | SGPR | Fixed LDS bytes | Private bytes | Register spills | Wave size |
|---|---:|---:|---:|---:|---:|---:|
| `void r4d_mxfp4_gated_dual_kernel<128, true, 8>` | 141 | 42 | 23744 | 0 | 0 / 0 | 32 |
| `void r4d_mxfp4_gated_kernel<128, true, 8>` | 121 | 49 | 23744 | 0 | 0 / 0 | 32 |
| `void r4d_gemm_mxfp4a8_decode1_kernel<128, 1, true, true>` | 110 | 32 | 19648 | 0 | 0 / 0 | 32 |

The dual RMT8 variant uses141 VGPR versus121 for old fused and110 for the baseline128-wide unsplit decode variant. Its fixed LDS equals old fused23744 bytes, versus19648 baseline. Sharing A therefore did not double W LDS, but keeping both accumulators increases reported VGPR demand. This supports register-pressure investigation; it does not establish an occupancy loss or explain a measured TPS outcome without execution evidence.

All12 fused configurations and40 baseline decode1 configurations report wave32, zero private storage and zero register spills. Resident-wave occupancy is not reported and is deliberately not guessed.

The static baseline comparison is DBK128/KS1/NTtrue/ABLKtrue, matching gate/up geometry; down projections can use split-K variants and need their own comparison.

Limitations:

- Static compiler resource counts, not measured resident waves, occupancy, memory stalls, throughput or achieved bandwidth.
- Comparison is the compiled build-deepinfer object files; object hashes preserve provenance, but final archived serving plugin identity is not proved by these files alone.
- VGPR counts are compiler metadata and may be rounded differently by hardware allocation granularity. No occupancy estimate is inferred.
- All selected kernels report zero private-segment bytes and zero SGPR/VGPR spills. This does not prove that register pressure is performance-neutral.
