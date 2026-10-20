# GPU-resident latest draft snapshots

Promoted from the measured prototype to default behavior. There is no snapshot enablement flag; the old `RADIANCE_EXP_DFLASH_SNAPSHOT` and `RADIANCE_EXP_PREFIX_NO_REFILL` controls no longer affect execution.

On the supported single-sequence/single-rank block-drafter path, the prefix cache retains the latest compatible aligned draft window per conversation prefix lineage in GPU memory. A continuation replaces its older snapshot and reuses equally sized storage. Unrelated cached conversations retain separate latest snapshots. Historical draft snapshots are discarded; a future history tier could place them in RAM if branching support is needed.

Storage is bounded by the existing target checkpoint-slot count and is included in the startup VRAM budget before weight/KV placement. The measured Qwen window is 20 MiB; eight checkpoint slots reserve at most 160 MiB, allocated lazily. One to four retained conversation snapshots consume 20–80 MiB. The requested GPU headroom is not reduced.

Capture/restore copies complete draft KV pages directly between device allocations on the compute stream. Token identity, live target checkpoint, logical rolling origin, valid context watermark, cancellation and invalidation checks remain mandatory for correctness. Unsupported requests or cache misses use ordinary draft refill. Capture currently covers compatible prefill checkpoints, not every decode crossing.

The experiment descriptions below preserve the historical pinned-host prototype used for the original benchmarks. They describe that old version, not current enablement or storage.

---

# Exact draft-window snapshot prototype

Enable `RADIANCE_EXP_DFLASH_SNAPSHOT=1`. Default is off. This is an actual copy/restore of draft KV pages, rather than the no-refill ablation. Supported deployment: one sequence, one rank, block drafter, prefix cache enabled, one compatible window KV group, text-only requests. `RADIANCE_EXP_DFLASH_CONTEXT_TRIM` must be off. Setting snapshot and `RADIANCE_EXP_PREFIX_NO_REFILL` together disables both with a warning and preserves ordinary draft refill. The implementation is compatible with the separate target-integrated context prototype because its capture hook executes after context projection and before the query writes speculative draft KV.

The PrefixCache instance owns one most-recent aligned target checkpoint's draft window. It copies all layers' complete page bytes (K, V and associated scale/storage bytes), ordered by layer and absolute logical block position. The recorded logical first-block position restores the correct rolling-cache mapping even if physical page IDs change. The blob is allocated in pinned host memory and capped at 64 MiB; replacing it releases the previous allocation first. Qwen's expected window is approximately 20 MiB; captured log bytes are authoritative.

Capture occurs only for an ordinary prefill step ending exactly at a committed target checkpoint. The engine calls `Scheduler::draft_snapshot_after_context` after real context projection is issued, before any query pass. Copies and completion use that rank's compute stream. Publication waits for completion; cancellation, eviction and replacement cannot free an in-flight host buffer. Cancelled or retired requests are not captured. A semantic watermark guard also refuses capture when physically allocated pages include prefix context that was never projected, such as a hit whose reconstruction backoff was refused. Decode crossings are not captured by this bounded prototype.

Admission first performs an uncapped target-prefix lookup. It removes reconstruction backoff only when the selected recurrent checkpoint has an exact matching snapshot: same checkpoint hash, position and live slot plus byte-for-byte token-prefix identity. Media requests always fall back. Restore happens after destination page allocation and before the target forward pass. Pages evicted by allocation of the upcoming chunk need no restore; the new context pass replaces that range. Restored draft watermarks cover the snapshot prefix, and normal context processing extends them. A failure invalidates the blob or target hit and retries through ordinary lookup/refill.

Target checkpoint retirement, detachment, tier deletion, prefix cache clear and cache reconfiguration invalidate snapshots. Model/drafter/cache-format identity is scoped to the owning configured PrefixCache instance; blobs never survive model reload or restart. This is not a multi-model, cross-process or disk-persistent format.

Logs provide direct evidence:

- `experiment draft-snapshot: C1 one-checkpoint pinned cache` confirms activation.
- `captured position=... bytes=... slot=...` records actual data capture.
- `restored position=... blocks=... slot=...` records real restore. A fast TTFT alone is not evidence of restore.

Compare cold and warm requests separately. Keep prompt/token seed, trained proposal shape, context limit, 11 GiB reserve and concurrency one fixed. Require a restore log for every supposed warm hit and verify accepted draft counts; compare full output token arrays against ordinary refill. Run both identical repeated prompts and appended prefixes, with 16/32/128-token completions. Most-recent-only snapshots can legitimately miss another prefix/checkpoint; those cases must report fallback rather than claim snapshot benefit. Synchronous capture and many page copies can cost more than the saved prefill; report the cold overhead as well as warm savings.

Host coverage in `mem_test` checks every byte across two layers and a nonzero rolling-cache origin after restoring into a fresh sequence, missing snapshots, deliberately incompatible tokens even with the same supplied hash, wrong position/slot, and invalidation on checkpoint retention eviction and cache clear. Scheduler coverage checks capture refusal after cancellation, unwritten-prefix rejection, and conflicting-flag fallback. GPU end-to-end equality and real restore logs remain necessary; host tests do not validate Qwen attention arithmetic or all lifecycle interleavings.
