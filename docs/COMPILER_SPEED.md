# Compiler speeds

Investigation on 2026-11-11. No build was run and no build configuration was changed. The observations below are leads to measure, not established speedups.

## Opportunities

1. **Try compiler caching.** `ccache` 4.12.3 is installed, but the current CMake cache does not configure a compiler launcher. It could save time when unchanged code is recompiled after branch switches or configuration changes; Ninja already skips unchanged objects in ordinary incremental builds. Start with C++, then verify HIP compatibility and cache hit rates separately. The default cache limit is 5 GiB, and the filesystem had 22 GiB free at inspection, so monitor disk use and eviction.
2. **Make parallelism configurable and measure it.** `build.sh` uses `-j$(nproc)`, which selected 20 jobs at inspection. The machine had about 40 GiB available memory, but swap was nearly full and the cgroup reported historical OOM kills. Those observations do not establish that a build caused the pressure. Compare elapsed time and peak memory at several job counts under representative workload; a lower count or a separate Ninja pool for memory-heavy HIP compiles may help.
3. **Investigate the expensive HIP compilation.** The existing Ninja log records `libr4d/r4d_gemm_iqr.hip` at 1,230 seconds and `r4d_gemm_fp8a8.hip` at 323 seconds. These are historical individual command durations, potentially from different builds and affected by concurrent load, not a controlled comparison. If the long compile repeats, consider splitting independent kernel instantiations into smaller translation units, measuring compiler memory and checking kernel parity.
4. **Use incremental and targeted builds for iteration.** The default script configures, builds all default targets, and runs fast tests. Building the affected target first can shorten feedback for localized changes; a complete build and required tests are still needed before treating the production build as ready. Avoid `build.sh -c` unless a clean build is necessary: it deletes the build directory and defeats incremental reuse.
5. **Measure host debug-information cost.** Effective host commands use `-O2 -g`. Reducing host debug information may improve compile time and disk usage, but changes debugging capability and requires validation. Optimized device builds already disable device debug information; do not weaken HIP optimization without validating the documented runtime and correctness constraints in `cmake/RadAddPlugin.cmake`.

## Suggested evaluation

When concurrent work permits, first make the job count adjustable and trial C++ caching. Record clean and incremental elapsed time, peak memory, cache hits and misses, and the workload present during each run. Compare like-for-like configurations, then separately evaluate HIP caching and any kernel source split. Keep the single production build and its required tests intact.
