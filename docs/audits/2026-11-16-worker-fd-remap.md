# Swift startup EMFILE: inherited descriptor staging

The worker failed before exec because the manager staged inherited descriptors starting at a fixed FD number, 1000. The running service's soft `RLIMIT_NOFILE` was 1024 (hard limit 524288). Only descriptors 1000–1023 were available to that operation, regardless of unused lower descriptors.

Swift had a complete 35-chunk saved cache. Together with the control socket, startup needed 36 temporary duplicates. The 25th failed with `EMFILE` (OS error 24), surfaced as `/opt/radiance/build/bin/radiance: Too many open files`. The manager held only 105 open descriptors when inspected; high-number staging, rather than its total descriptor count, explained this incident.

## Fix

The child now stages sources above the actual highest destination descriptor, then installs every destination using `dup2` and closes all temporary descriptors. Staging all sources first preserves source/destination cycles. The callback remains allocation-free after fork and uses async-signal-safe syscalls. Worker descriptor numbers and the manager protocol are unchanged.

## Recovery and validation

- Temporarily raised only the running manager's soft limit to 4096, within its existing hard limit. Swift then started with `--mem-kv-adopt-chunks 35` and adopted the saved cache successfully, confirming the failing path.
- A separate reproduction at soft limit 1024 reproduced the old behavior exactly: 24 temporary duplicates succeeded, then error 24.
- Four new fork/exec regression tests cover 35 cache chunks at limit 1024, control-only startup at limit 64, cyclic source/destination mappings, scratch cleanup, inheritable destination flags and invalid-source errors without parent descriptor damage. Limits change only in forked children.
- All **128 Rust workspace tests passed**. The entire production tree was rebuilt; the final whole-tree build completed successfully.
- Restarted the manager from the latest build, returning to the unchanged service limit of **1024**, with no persistent limit increase. Swift started, restored its saved state from its configured directory, and served a real `/v1/chat/completions` request with HTTP 200. The manager had 92 open descriptors at the final snapshot; the Swift worker was ready and also inherited limit 1024.

The post-manager-restart live startup used the directory restore path (zero inherited cache chunks). The 35-chunk case under limit 1024 is verified by the fork/exec regression through the same remapping helper; the earlier live 35-chunk recovery used the temporary 4096 limit. These are distinct checks.

[Incident/recovery log](evidence/2026-11-16/worker-fd-remap/route.log), [old-path reproduction](evidence/2026-11-16/worker-fd-remap/old-bug-reproduction.json), [regressions](evidence/2026-11-16/worker-fd-remap/regression.log), [workspace results](evidence/2026-11-16/worker-fd-remap/workspace-tests.log), [deployment](evidence/2026-11-16/worker-fd-remap/deployment.json).

Completed scratch and the extra test-only `target/` directory were removed after retaining receipts. The production `build/` tree and its Cargo cache were preserved. Unrelated working-tree changes were preserved.
