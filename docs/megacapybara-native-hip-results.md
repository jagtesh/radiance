# Native HIP matrix replacements on the R9700 — 2026-10-31

The recovered Tiny engine now runs its eight small FP4/FP6/FP8 projection
entries through compiled HIP, with AMD FP8 WMMA for larger row counts and
native FP8 DOT4 for one/two rows. This is a measured improvement over a fresh
translated baseline. It remains a partial port: the original native host,
ZLUDA, other translated kernels and the previously validated compatibility
adapters remain in the inference configuration. Radiance forest integration
and Radiance weight-format support are separate work.

## Fresh request measurements

Same genuine Tiny checkpoint, R9700, concurrency 1, context 1024, FP8
activations, BF16 KV, greedy seed 42, no prompt reuse. Each row below uses
three repeated counting requests, each with 30 input and 64 output tokens.
The times include prefill and ordinary nonstreaming HTTP completion. Heavy
observers, GDB and driver tracing are absent from both baseline and candidates.
Required compatibility hooks remain. All GPU work was serialized using
`/tmp/radiance-gpu-experiments.lock`.

| Execution | Median request seconds | Output tokens/s including prefill | Speedup over translated target |
| --- | ---: | ---: | ---: |
| Translated scalar target, fresh baseline | 133.286 | 0.480 | 1.00x |
| First native FP16-WMMA target | 10.060 | 6.362 | 13.25x |
| Native FP8 DOT4/WMMA target | 5.554 | 11.523 | 24.00x |
| Native linear DFlash, draft length 1 | 3.973 | 16.109 | 33.55x |
| Native forest, draft budget 15 | 1.626 | 39.356 | 81.96x |

The baseline repetitions were 133.260/133.286/133.305 seconds. Final native
target repetitions were 5.544/5.554/5.565 seconds; linear 3.967/3.986/3.973;
forest 1.626/1.637/1.626. Every candidate matched the baseline's returned
message text, token usage and finish reason for HELLO, JSON42 and all three
counting requests. This is HTTP text/usage parity, not an internal accepted-ID
trace: GDB was deliberately absent from these measurements.

The counting fixture is predictable and gives the forest unusually high
acceptance: its last request committed 64 tokens in nine rounds (7.11 tokens
per round). The server reported approximately 51 tokens/s for its generation
phase, while the useful whole-request rate above is 39.4 tokens/s. This does
not establish that rate on general tasks or achieve the unverified 100–200
tokens/s ambition.

Median server occupancy deltas separate the request phases:

| Execution | Prefill seconds | Generation seconds |
| --- | ---: | ---: |
| Translated target | 8.190 | 125.121 |
| Native target | 0.375 | 5.194 |
| Native linear DFlash | 0.384 | 3.594 |
| Native forest | 0.385 | 1.248 |

These are server accounting intervals, not kernel-only timers or streaming
time-to-first-token. Small differences from HTTP elapsed time come from the
accounting boundary. Original warmup timings and startup durations are also
retained in the summary; differing compiler-cache state makes startup an
inappropriate steady-state throughput comparison.

[Machine-readable timing summary](../experiments/megacapybara/results/20261031-native-hip-timing-v8/summary.json)
links the original run receipts and contains all samples, response hashes,
phase measurements and comparisons. Each receipt retains argv, selected
environment, requests, responses, models, process mappings and artifact hashes.

## Original longer fixtures, context 4096

The original v21 coding and sampled requests were replayed unchanged, including
their explicit 64-token diagnostic caps, against fresh native target and forest
processes. These are one measurement per fixture, not repeated medians.

| Original fixture | Input/output tokens | Native target HTTP seconds | Native forest HTTP seconds |
| --- | ---: | ---: | ---: |
| Coding, greedy, medium reasoning | 2045 / 64 | 25.786 | 23.148 |
| Sampled, temperature 1, top-k20, top-p .95, seed42 | 2052 / 64 | 25.925 | 22.989 |

The coding prefill takes 20.486/20.729 seconds and generation accounting takes
5.391/2.380 seconds for target/forest. Thus longer-prompt latency is dominated
by prefill: whole-request output rates are 2.48/2.76 tokens/s on coding and
2.47/2.78 on the sampled fixture. The fast counting result is not a general
whole-request rate for long contexts.

HELLO, JSON42 and the greedy coding messages and usage match between the new
target and forest. The new target's coding message/usage also matches the old
v22 target control. Both sampled requests complete their 64-token caps, but
their messages differ between target and speculative modes; exact seeded
sampled-stream and sampled-law parity are not established here. Forest configs
retain `--no-draft-tree-sampled`: the sampled fixture exercises the original
sampled fallback, not sampled-tree serving. Long outputs remain task-specific
reasoning prefixes, not finished coding/reasoning answers.

[Held-out summary and full receipts](../experiments/megacapybara/results/20261031-native-hip-heldout-v8/summary.json)
record both fresh runs, phase costs and message comparisons. There is no new
translated context4096 control in this replay; use the matched context1024
comparison above for the fresh translated/native speedup claim.

## What changed

`lower_mxf.py` and related Python scripts generate PTX offline. ZLUDA compiles
that PTX to GPU code. The previous slowdown was not Python interpreting each
matrix operation. The native ELF and new C++ timing harness execute without a
Python runtime loaded; process maps are retained for each successful run.
Python is used only for preparation, independent validation and offline reports.

The replacement directly reads the original packed checkpoint and E8M0 scales.
No model bytes are changed, no checkpoint is converted, and there is no
requantization. Every finite FP4/FP6 code is exactly representable in E4M3;
native byte permutations and exponent rebiasing map those codes to FP8.
The larger-row path uses
`__builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12`; the small-row path uses
`__builtin_amdgcn_dot4_f32_fp8_fp8`. Accumulators and block scaling remain FP32.
The original eleven-argument ABI, output layout and split-K atomic destination
are preserved. Unsupported contracts fail before launching a replacement.

The observed native routes include single-row target head projection
`N=248320,K=5120`, target FP8 projection `N=96,K=5120`, larger-row target
projections and genuine DFlash FP6 projections. First occurrences of each
format/row band are logged without tensor readbacks. Native kernel bodies have
no allocation, synchronization or CPU transfer and work inside stream capture.

AMD's [WMMA builtins reference](https://rocm-handbook.amd.com/projects/amd-rocm-optimization-guide/en/docs-1.0.0/compiler-builtins/rdna/rdna4-dense-wmma-builtins.html)
and [RDNA4 ISA](https://www.amd.com/content/dam/amd/en/documents/radeon-tech-docs/instruction-set-architectures/rdna4-instruction-set-architecture.pdf)
document the relevant hardware operations. The retained disassembly independently
shows actual WMMA, DOT4 and byte-permutation instructions in this build.

## Correctness evidence and limits

- The final native library passes **71 guarded arithmetic/checkpoint cases**:
  all four formats, actual M=1/2/8/16, full/split K, narrow output tails,
  deliberately subnormal FP8 activations and genuine target/drafter groups.
  The drafter FC tests use K=25600 and first/last 128-row groups. Inputs and
  allocation guards remain unchanged. A strict scalar HIP FP6 oracle is also
  available; the first FP16 candidate's 54 cases checked that oracle as well.
- The final adapter passes **96 complete launch cases**, covering ordinary and
  extended submission, default/legacy/per-thread/explicit streams, graph replay,
  N=144 tails and split-K accumulation. Sixteen additional unsupported-argument
  calls correctly fail. Their intentional error log lines are negative tests.
- FP32 summation order changes. These are bounded numerical comparisons, not
  bit-identical arithmetic. The final arithmetic suite's maximum error divided
  by the sum of absolute dot products is `1.822e-7` (gate `2e-6`). Absolute errors
  are retained per fixture. Exhaustive E8M0 extremes, NaN/overflow behavior,
  arbitrary aliasing, every checkpoint tensor and larger-row PIPE/GEMM are not
  covered by this gate.
- Existing capture-observer, launch/error propagation and fused-sequence CPU
  regressions pass with the new hook compiled in. The C++ runner rejects a
  mismatched native-artifact hash before acquiring the GPU lock or spawning.
- The first new whole-library probe omitted `CU_LIBRARY_BINARY_IS_PRESERVED`,
  which this ZLUDA version requires for lazy kernel lookup. It failed with
  error 801 before launching. That fixture failure is retained in `native-hip-adapter-v8`;
  `native-hip-adapter-v8b` uses the engine's actual loader option and passes.
- The old target-v22 versus forest-v21 accepted-token comparison was closed
  separately: HELLO 3, JSON 12 and coding 64 captured IDs match exactly. That
  historical comparison does not certify the new floating-point implementation.

Final arithmetic evidence:
[receipt](../experiments/megacapybara/results/20261031-native-hip-gemv-dot4-v8/receipt.json).
Final adapter evidence:
[receipt](../experiments/megacapybara/results/20261031-native-hip-adapter-v8b/receipt.json).
Broad quality, completed long tasks, sampled-law parity, sampled trees,
concurrency and ComfyUI co-residency remain separate gates.

## Run it

The final local bundle is `build/megacapybara-native-gfx1201-v8`. Existing
references, model files and deployed services are preserved. The new bundle
is isolated; its launcher checks pinned engine/settings/native hashes before
and after execution and stops its own child process group. It refuses an
occupied GPU lock, foreign port owner or existing output directory.
Compressed copies of the final executables, native sources, complete audit
include sources and checksum manifest are retained in the
[artifact snapshot](../experiments/megacapybara/results/20261031-native-hip-artifacts-v8/manifest.json).

Repeat the measured native forest run, with no Python process in inference:

```sh
build/megacapybara-native-gfx1201-v8/native-timing \
  experiments/megacapybara/results/20261031-native-hip-timing-v8/forest-hip.json \
  /tmp/mc-native-forest-$(date -u +%Y%m%d-%H%M%S)
```

Choose `target-hip.json` or `linear-hip.json` for the other modes. The harness
performs the original warmups, executes the declared fixtures, writes all
receipts and exits. Port 18948 must be available. It is a bounded benchmark
launcher, not a new general production service manager.

For a fresh build and pinned configuration preparation:

```sh
bash experiments/megacapybara/unchanged-engine-translators/build-native-hip.sh \
  build/megacapybara-native-NEW
python3 experiments/megacapybara/unchanged-engine-translators/prepare_native_timing.py \
  --out experiments/megacapybara/results/NEW-native-jobs \
  --library build/megacapybara-native-NEW/native-gemv.so \
  --audit build/megacapybara-native-NEW/native-audit.so --dot4-small
```

Preparation is CPU-only and verifies the complete genuine checkpoint hashes.
The existing pinned runtime/PTX archives and official CUDA headers used by the
compatibility layer are still required. Removing the native preload and native
GEMV selection restores the original translated matrix route; the generated
`target-translated.json` provides that explicit control. All builds use fresh
directories to avoid replacing libraries mapped by a running engine.

All final serving runs exited cleanly. The final
[cleanup check](../experiments/megacapybara/results/20261031-native-hip-timing-v8/cleanup-check.json)
confirms no native engine remains, the shared GPU lock is available and port
18948 is reusable.
