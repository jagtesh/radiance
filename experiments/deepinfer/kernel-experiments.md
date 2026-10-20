# Kernel experiments: sampler, MXFP4 activation, low-bit KV

## Implemented opt-in server paths

Both defaults remain off. Restart the server between variants (environment is sampled once).

- `RADIANCE_EXP_SAMPLE_TEMP_MASK=1`: resolves `sample_temp_mask`, an exact composition of temperature and grammar mask over f32 logits. Eligible when some row is masked and no row uses the direct greedy path; otherwise the existing chain runs. Penalties/DRY remain before this stage; top-k, top-p, min-p, typical, XTC, late temperature and RNG retain their original order. The optional kernel must resolve; unavailable libraries fall back to the ordinary chain. Requires a rebuilt libr4d and core.
- `RADIANCE_EXP_SAMPLE_SKIP_IDENTITY_TEMP=1`: omit the temperature launch if every staged row has temperature <=0 or exactly 1, matching the existing kernel's early return. Does not skip late temperature. This helps `temp_last` workloads (whose early temperature is staged as 1) and identity-temperature workloads, not default temperature 0.6 requests.

Run baseline, each variable separately, then both. Include an unconstrained sampled prompt (`temperature:1`), constrained JSON/grammar (`temperature:0.6`), `temp_last`, and a mixed greedy/sampled batch; use fixed seeds and compare emitted tokens exactly. Use identical model, prefix-cache state, requested tokens and sequence counts. Grammar constraints must actually set `RAD_SP_MASK` for the fused path to be exercised. JSON requested only through prose is not a constrained workload. The component benchmark proves the fused arithmetic independently of grammar request compatibility.

No fused rejection sampler was substituted: the existing `sample_chain_f32` has different filtering, inverse-CDF and proposal interfaces and cannot preserve the active chain's semantics.

## Build and run component measurements (one GPU job at a time)

On the ROCm GPU host, from repository root, after rebuilding the libr4d plugin:

```sh
hipcc -O3 -std=c++17 -Iabi experiments/deepinfer/kernel_components.cpp -ldl -o /tmp/radiance-kernel-components
/tmp/radiance-kernel-components /absolute/path/to/rebuilt/libr4d.so 248320 17408 200 > experiments/deepinfer/results/kernel-components.jsonl
```

Use actual Qwen FFN width if different from 17408; find it in startup graph/model config. Keep plugin artifact paths explicit in the recorded invocation. Repeat the executable three times and retain each raw JSONL. Component results reuse the same buffers, with cache residency varying by shape; they do not rotate through a full model’s weight/cache working set. They are **not** full-model benchmarks or claimed server throughput improvements.

The executable covers M=1,8,32,128:

1. Compares separate `sample_temp_f32` + `sample_mask_f32` against `sample_temp_mask_f32` byte-for-byte, including masked, unmasked, invalid-mask and mixed-temperature rows. The M=1 case has a valid active mask; larger cases mix these conditions. A mismatch or device/API error exits nonzero before recording performance for that shape.
2. Times separate and fused stages with nonidentity temperature, and the identity-temperature early-return launch. Parameters stay resident on device during timing. HIP events exclude the parameter staging and host serving path; CPU launch submission can leave queue gaps inside the measured interval. Repeated scaling uses temperature 1.001 to avoid overflow over the standard 200 iterations.
3. Times the existing `gated_quant_fp8` stage reading a bf16 gate/up intermediate. The logged `activation_us` is the cost of that stage alone; `avoidable_intermediate_write_read_bytes` counts both materialization and reread. These measurements bound an investigation into MXFP4 GEMM epilogue fusion; no MXFP4 fused GEMM has been implemented and no speedup is claimed. Split-K reductions, gate/up pairing and 128-channel quantization sharing require a joint redesign before this can become an exact kernel.
4. Times synthetic signed INT4 group-32 packing/unpacking, recording relative L2 and max absolute reconstruction error. Storage is 0.625 bytes/element (0.5 packed code + 4-byte scale/32). This is **not** DeepSeek's KV format, not FP4, not an attention implementation, not a numerical quality test on actual Qwen K/V, and not a server KV-dtype switch. It establishes runnable low-bit storage feasibility only. Report production FP4 KV optimization as unimplemented; real attention integration and task-quality validation remain open.

## Acceptance and interpretation

- Kernel correctness: zero byte mismatches in every measured sampler shape; no HIP errors.
- Server correctness: same seeded outputs for baseline/variants on eligible workloads and all fallback cases.
- Performance: report absolute microseconds and end-to-end requests separately. A single-launch saving may be below whole-model noise. Record this honestly.
- MXFP4 and low-bit KV component outcomes remain opportunity measurements, not completed production optimizations.

Host-only validation completed before handoff: `g++ -std=c++17 -fsyntax-only -Iabi -Icore -Icore/sample core/sample/sampler.cpp` and `g++ -std=c++17 -fsyntax-only -Iabi -Ilibr4d libr4d/r4d_rows.cpp` passed. HIP source compilation and GPU measurements are delegated to the sequential GPU runner using `/opt/rocm/core-10.0/bin/hipcc` (not present on PATH). A host-chain test also checks that enabling optional fusion against libref preserves constrained seeded sampling and mixed greedy/sampled fallback.
