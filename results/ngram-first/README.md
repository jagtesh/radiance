# CPU-first block drafting: host validation

Source tested: `aa68dbf4` (2026-11-09). Implementation checkpoint: `2d9f0d3f`.
The pre-existing GPU-budget/coexistence working tree was preserved in `0adfbc62`.

The binary and five affected test targets built successfully. The local reference
kernel plugin initially had ABI 15, while this engine uses ABI 30. Rebuilding
`libref` resolved that test prerequisite; `sample_test` now depends on it. The final
five suites passed with no skipped cases: 533 cases and 1,682,570 checks. See
`host-validation.json`, `host-tests.log`, and `host-test-details.log`.

Coverage includes strict configuration and help reporting; bounded lookup and
ambiguity rejection; feedback cooldown and recovery; request-slot reuse; CPU/GPU
row selection and device proposal publication; preserving context rows for CPU
hits; rejection across a KV page boundary; shortening the fallback block after
rejection; eligibility/output limits; metric export; and clearing/rebinding the
neural proposal law through the actual host sampler.

`before-context-reservation.log` is an intentional regression receipt: the two
page-boundary cases ran against the build before the explicit reservation fix
and produced 14 missing-slot assertions. Both cases pass in the final scheduler
suite. It is not a report of a remaining failure or a live-service fault.

The host path checks scheduling and sampler behavior, not GPU kernel execution.
GPU cascade execution, GPU output parity, co-residency and end-to-end throughput
are **pending / not tested**. No GPU device nodes were available in this execution
environment. No live service was restarted, unloaded or reconfigured. The new
option is off by default; no serving speedup is claimed from these host tests.

Operation and the routing policy are documented in [NGRAM_FIRST.md](../../docs/NGRAM_FIRST.md).
