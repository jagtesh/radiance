# Final validation

- Isolated gfx1201 HIP build succeeded after the V2 profiler and scheduler safeguards.
- `LD_LIBRARY_PATH=/opt/rocm/core-10.0/lib ctest --test-dir build-deepinfer -LE 'gpu|oot' --output-on-failure -j4`: **39/39 passed**. See radiance-deepinfer-final-tests.log.
- Serving matrices: **46 cases, 460/460 successful measured requests**. Three corrected component repeats passed; all sampler byte mismatch counts were zero.
- Shared GPU: **9/9 successful images**, **38/38 successful concurrent LLM requests**, plus **19/19 successful matched idle reference requests**. Request intervals verify image/LLM overlap. All 19 matched idle/concurrent token arrays were identical.
- Original/default-off paired baseline: 9/9 exact token-array matches. Grammar baseline/fused: 9/9 matches and valid JSON in all18 outputs.
- Final Python compilation and `git diff --check` passed.
- Both original services active; Radiance healthy with0 in-flight requests; Comfy queue empty; original production executable hash matches preserved binary. See final-host-state.json.

`final-source.patch` captures tracked implementation/test changes and excludes the user's preexisting build.sh edit. `experiment-files-sha256.json` fingerprints runner/manifests/documentation. Per-case invocations retain actual binary hashes; source changed between initial serving and corrected profiler/budget suites as explicitly recorded.

Initial validation failures (plugin runtime path, scheduler weak-fake fixture, optional sampler fallback, awk portability) were corrected and are superseded by the final passing run. Shared-runner integration failures involving Comfy's empty unload response and76MiB persistent runtime allocation were corrected; failure logs remain here. Superseded V1 profiler and initial component data remain in sibling superseded directories, excluded from active aggregates.

These runs do not exhaustively validate cancellation, all EOS/rollback/cache-eviction paths, model quality under low-bit KV, or cross-process scheduling fairness. Default-off source prototypes were not deployed. Pipeline execution, exact draft snapshots, full MXFP4 activation/GEMM fusion and FP4 Qwen attention are not implemented.
