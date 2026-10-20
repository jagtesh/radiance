# Native AQL sampler diagnosis

These experiments address the normal-HIP submission confound in the earlier component harness. They do not implement DeepInfer's full fused sampler.

## Build and component run

Build the `rad-native-sampler` target in the isolated Radiance build. It links the same `rad_core` AQL implementation as the server, exporting the same launch interception. It refuses the host and HIP backends.

```sh
cmake --build <isolated-build> --target rad-native-sampler radiance
<isolated-build>/bin/rad-native-sampler <isolated-build>/radiance_home/kernels/libr4d.so 20
```

The executable emits JSONL and exits nonzero on device errors, failed capture, or different candidate/token results. Run three times, sequentially, with dedicated GPU access. No model is loaded; temporary component allocations are small and do not justify changing serving concurrency or the user's 11 GiB reserve.

For M=1 and M=8, it measures the actual existing top-k, top-p, min-p and categorical-pick kernels after either separate temperature/mask kernels or the experimental combined temperature/mask kernel. It uses f32 logits at padded vocabulary 248320, candidate width 1024, top-k 40, temperature 0.6, top-p 0.9, min-p 0.02 and fixed seeds. The full candidate index/value planes and selected tokens must match byte for byte before timing. Masks are synthetic active masks; no host grammar compilation or mask creation is timed.

Each tape contains 32 complete chains. Each chain first resets its logits with a D2D copy because temperature modifies them in place. Tape replay runs native AQL dispatch packets using `rad_event_*` timing; there is no normal-HIP per-kernel launch loop. JSONL reports `us_per_chain`, the tape record count and comparison status for `split`, `temp_mask_fused` and `reset_copy_only`. The latter quantifies reset overhead separately: do not blindly subtract it, since cache effects and overlap can differ. Even native tape timing measures this synthetic workload, not full-model throughput. A sequence of repeated short tape submissions can still have producer/queue gaps; report complete event intervals and use serving per-op diagnostics to triangulate.

This is a full *supported sampler chain* measurement (temperature/mask/top-k/top-p/min-p/pick). Penalties, DRY, typical, XTC, logprobs, vocab-parallel gathers and late temperature remain outside this fixture. It is not a full DeepInfer algorithm port or a substitute for those semantic checks.

## Prove native serving selection and actual cost

Run diagnostic cases with `RADIANCE_EXP_SAMPLE_AUDIT=1`, adding `RADIANCE_EXP_SAMPLE_TEMP_MASK=1` for the fusion variant. Preserve `--max-num-seqs 1 --gpu-headroom-mib 11264`. Counters are off by default, allocate no stage-path containers, and add no device events or synchronizations.

`D sampler_audit {...}` lines report cumulative sampled steps/rows and successful issued operations for penalties, DRY, temperature, mask, temp_mask, argmax, top-k, top-p, min-p, typical, XTC, late temperature, pick, logprobs and other stages. They print before every 129th sampled step and at sampler destruction. Counts mean successful runtime submission; later stream completion plus valid outputs proves completed execution. Startup declaration alone is insufficient. Use graceful shutdown to retain the final counters; SIGKILL cannot run destructors.

Cover greedy, ordinary sampled, and truly constrained sampled requests. The constrained fusion case must show `temp_mask > 0`; ordinary/greedy fallback cases must show `temp_mask == 0`. Capture complete outputs and check seeded token parity against the baseline.

Use `--profile-ops` from the rebuilt binary with `Ctx::finish_auxiliary_issues()` after `sampler.run`. Earlier binaries collected model events before sampling and then discarded pending sampler events on the next step; their tables cannot establish sampler cost. Run this diagnostic separately and save native device event durations for **all** sampler stages, not just temperature/mask. Profile output includes calls, total milliseconds, microseconds/call, device/host site and geometry. Save the shutdown table and cumulative audit counters. Sum sampled chain stages for chain cost, while retaining argmax/draft-selector costs separately. This flag disables recorded passes and alters synchronization; its numbers diagnose component cost and cannot establish a throughput gain. Repeat any performance comparison without profiling or audit logging, with identical C1/11 GiB configuration and ABBA ordering.

## Remaining decision

If sampling is a material fraction of decode and whole-chain native timings justify it, investigate actual normalization/radix/filter/pick fusion with an explicitly supported parameter contract. The current experiment saves one launch and one logits pass only. It cannot establish the value of DeepInfer's two-launch sampling/rejection design or its CUDA PDL mechanism on RDNA4.
