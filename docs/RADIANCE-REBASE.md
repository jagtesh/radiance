# Radiance upstream rebase

Upstream 1.12 (`248ecf5`) plus the model author's M2XFP4 implementation is the
new base. All 36 local commits through the update/rebase checklist have replayed
onto it in `update/local-rebased`. The validated history is now on `main`. The complete original application/update
history is preserved at `backup/pre-local-rebase-20261025`, with its pre-update
tip also preserved at `backup/pre-radiance-update-20261025`. No running inference process was restarted.

## Progress

- [x] Preserve the pre-update history.
- [x] Integrate upstream 1.12 plus model-required M2XFP4 support separately.
- [x] Establish the baseline: 103 host tests pass, one `ops_doc` skip, zero failures.
- [x] Replay all local application/deployment history in an isolated worktree.
- [x] Audit overlapping native changes and resolve conflicts deliberately.
- [x] Pin the combined upstream/M2/local engine patch and source tree.
- [x] Rebuild the merged engine: 104 host, 33 inference/router and eight MCP checks pass.
- [x] Select the validated next-load profile and retain the original 1.3 rollback.
- [x] Move `main` to validated rebased history and commit the final receipts.

## Feature decisions

| Local change | Rebase decision and boundary |
| --- | --- |
| Device-resident DFlash proposals | Superseded by upstream's `issue_block_drafter`/`finish_block_drafter`, card acceptance, `ADV_BTAKE`/issue-ahead and resource ownership. Do not restore the old C1-only pending-query/`ADV_BLOCK_PATCH` transport or its sampler eligibility API. |
| Latest draft-window snapshot per conversation | Retained for TP1/C1, one windowed group, no uncached trunk group. Upstream window checkpoints explicitly exclude drafter windows. Exact prefix/slot/position identity, checkpoint eviction and bounded memory accounting remain required. |
| Snapshot ordering | Adapted to upstream's issue-before-commit loop: a reserved target checkpoint may acquire its draft bytes after context projection, but `draft_snapshot_has` refuses it until target commit makes the checkpoint valid. The stream fence completes the target save and draft copies before cancellation/eviction can free them. |
| Snapshot memory budget | Retained as a separate fixed GPU term alongside upstream's new prefetch/staging accounting. Maximum storage is reserved before pool placement; it does not borrow the configured headroom. |
| Temperature/mask sampler fusion | Retained as an optional exact op, with ordinary-chain fallback. Greedy, raw-logprob, tensor-parallel and newer upstream n-gram paths remain upstream's. |
| Identity-temperature omission | Already present upstream; retain that implementation and the local grammar/temperature-last regression test. |
| MXFP4 gate/up + SiLU + FP8 fusion | Retained for the previously bounded TP1/C1, M<=8 MXFP4 shapes, including the DFlash MLP. M2XFP4 keeps its own kernels. New clamped SwiGLU and BF16 consumers take upstream's unfused path, as do runtime-LoRA targets declined by the builder. |
| Prepared top-k | Not carried into the active sampler. It never earned promotion and conflicts with upstream's new chained top-k body. Its old implementation and results remain in the original history/backup. |
| Native AQL completion tracing | Retained as build-time opt-in, unconditionally excluded from Release. Preserve upstream chain barriers and event/ride ownership. Tracing-enabled AQL syntax compilation is checked separately from the Release build. No current GPU timing validation is claimed. |
| Experimental sampler/stage audit counters | Kept in the legacy source patch rather than grafted over upstream's newer sampler stages. Old audit/profile environment switches are not a supported validation route for 1.12; per-op profiling and the guarded native tracer remain separate. |
| Sampler auxiliary profiling | Retained with a regression test: collect issues outside `run_step` without losing or double-counting brackets. Unprofiled execution adds no synchronization. |
| Old scheduler experiments | Old verify-prefix, calibrated prefill-budget and context-trim/context-in-target experiments are not active. They never earned production promotion; upstream now has its own short-block/adaptive, prefill-interleave and issue-ahead policies. Historical scripts setting their variables are not supported 1.12 ablations. |
| Five ordered research kernel candidates | Preserve exact 1.3 implementation in `experiments/deepinfer/legacy-native-1.3.patch` plus runners/results. Keep upstream's newer chained launches, strides, anchor/store policy and tuning in active code: no candidate showed a serving gain. See `experiments/deepinfer/REBASE-NATIVE-EXPERIMENTS.md`. |
| Idle prefix-cache expiry | Upstream defaults to a one-hour TTL, including VRAM entries. Pin `--prefix-cache-ttl 0` in the serving profile to retain the previous no-idle-expiry behavior; router process TTL is a separate setting. |
| Full-context MiB rounding | Superseded by upstream's ceiling-rounding fix, including tiny pools. Retain upstream implementation plus the local full-context regression. |
| Runtime library discovery | Superseded by upstream's explicit linker RPATH for the selected ROCm runtime. Do not restore the older global CMake install-RPATH override; upstream avoids an empty search-path entry during installation. The new executable is checked for missing dynamic libraries. |
| Native research fixtures | Remain source-controlled; `RAD_BUILD_LOCAL_EXPERIMENTS` defaults off, separate from serving and the host regression suite. |
| Python inference, workflows, routing, MCP and deployment | Replayed unchanged. A tree comparison against pre-rebase `main` verifies these application/config paths are identical before the deliberate new native-profile selection. |

## Validation boundaries

The baseline run first hit host CPU/timing budgets. Serial reruns passed the
scanner and grammar checks; the quantizer passed all 396 checks but used about
34 CPU-seconds against the default 25. The reproducible build JSON sets one test
job and upstream's supported CPU-budget scale of two. No numerical assertion,
tolerance or test selection is relaxed. The baseline full serial run passed
103 tests and skipped one schema-documentation check because `spechub.so` could
not be inspected by `rad-schemas` under that test environment.

The schema skip was diagnosed as missing standalone-tool ROCm library lookup;
`test_library_dirs` in the build JSON resolves it without changing serving. The
manual schema run reports 249 rows and zero disagreements.

The final merged engine must pass that tier again, including the adapted
snapshot tests. Compile-time checks and host emulation do not establish live GPU
correctness, speed, maximum-context prefill or coexistence of the new engine.
The old 1.3 binary/plugin bundle remains intact; a future model load discards
its in-memory KV. This operation does not unload it or reload llama-swap.

The final merged host run passed 103 tests with one schema skip and no failures;
a targeted schema rerun with the configured ROCm directory passed, giving 104
distinct passing tests. Adapted snapshot, stale-identity/retirement, cancellation,
unwritten-prefix, grammar/temperature and auxiliary-profiling cases all ran.
The clean application run passed 33 inference/router tests and eight MCP tests.
See [the validation receipt](radiance-engine-update-validation.json).

The final live check kept router PID 2068841 and Radiance PID 2076399 unchanged.
The resident server still reports 1.3.0, context 262144 and the same KV groups/
allocations. `radiance-swift` and `z-image` remain resident. No reload or restart
was performed. The new executable/plugins apply only on a later backend load.
