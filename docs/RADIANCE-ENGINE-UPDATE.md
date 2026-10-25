# Radiance engine update

## Target and progress

Radiance 1.12.0 (upstream `248ecf5`) with the model author's required M2XFP4
support (`ea09085`, packer fix `f415103`) and reviewed local production features.
M2XFP4 is not in upstream main at this revision. Additive kernel-registration
conflicts retain both upstream's new rows and the model's M2 rows.

- [x] Fetch upstream and the required model-format implementation.
- [x] Preserve pre-update history at `backup/pre-radiance-update-20261025`.
- [x] Build the upstream + M2 baseline: 103 host tests pass, one skip, no failures.
- [x] Rebase all 36 local commits in isolation and audit native overlaps.
- [x] Pin a combined M2/local feature patch and exact engine tree.
- [x] Build and validate the merged engine: all 104 host tests pass, including the schema rerun.
- [x] Select the validated next-load profile and retain explicit rollback.
- [x] Move `main` to validated rebased history; record unchanged live processes.

The first trial rebase stopped at 31 native-file conflicts and was aborted. The
follow-up rebase resolves them deliberately, adapting reviewed local features
over upstream's scheduler, cache, sampler, ABI and kernel changes. See
[the complete feature decisions and progress](RADIANCE-REBASE.md).
Application/workflow/MCP code and settings replay unchanged, except for the
subsequent deliberate selection of the new native engine bundle.

## Reproducible build

`deploy/radiance-update/build.json` owns the upstream revision, combined engine
patch/digest, exact source tree, compiler/runtime paths, gfx1201 target, build
location, build/test parallelism, host CPU-budget scale and test-only runtime-library directories. `engine.patch`
contains both integrated M2 support and the adapted local native changes, so
reproduction does not depend on a mutable feature branch. The source-only engine
branch is `update/radiance-1.12-m2xfp`; the complete rebased application branch is
`update/local-rebased`.

```sh
python3 scripts/build-radiance-update.py --check
python3 scripts/build-radiance-update.py
```

The helper prepares an isolated worktree when absent, checks its exact clean tree,
builds and runs upstream's host-only `fast` tier. It does not restart services or
replace the original `build/bin` and `build/radiance_home`. Engine sources are at
`build/upstream-update`; the new bundle is `build/radiance-1.12-m2xfp`.
Imported model-author runbooks describe that author's host, not this deployment.
`RAD_BUILD_LOCAL_EXPERIMENTS` and `RAD_ENABLE_NATIVE_TRACE` are explicitly off in
the build JSON. Native tracing is additionally excluded from Release even when
its option is enabled. The diagnostic-enabled AQL code passes a separate syntax
compilation check; that is not a GPU trace validation.

## Profile and rollback

The prepared `radiance-swift-1.12.json` selects the new executable and matching
plugin bundle together. `radiance-swift-1.3.json` preserves the complete original
command/environment. Neither profile changes model weights or downloads them.
The prepared profile preserves full training context (`--max-model-len 0`),
6144 MiB headroom, FP8 KV, one sequence, queue bound five, max-n one, batching and
medium reasoning. It explicitly pins eight recurrent-checkpoint slots at interval
2048, matching the previous defaults; 1.12 otherwise auto-sizes the host store.
`--prefix-cache-ttl 0` preserves the previous lack of idle cache expiry, overriding
the new one-hour default. This is separate from llama-swap's process TTL.

After validation, selecting the new profile affects the next ordinary backend
load only. No SIGHUP, unload or restart is needed to stage it. A resident process
continues to use its original executable/plugins and KV cache. A later model
replacement loses that process's KV. To select the old bundle again, copy
`deploy/radiance-update/radiance-swift-1.3.json` over
`deploy/llama-swap/profiles/radiance-swift.json`; this too affects the next load.
Do not copy new plugins over the old mapped bundle.

## Validation boundaries

Host tests run serially with upstream's supported CPU-budget scale of two, set
in the build JSON. The first parallel baseline run hit grammar/scanner timing
checks that passed serially; the quantizer passed all 396 checks but used about
34 CPU-seconds against an upstream 25-second budget. No numerical assertion,
tolerance or test selection is relaxed. The full serial baseline passed 103
and skipped `ops_doc` because `spechub.so` could not be inspected by `rad-schemas`.
The final merged engine requires a fresh run with the adapted local tests.
The schema skip was traced to standalone `rad-schemas` being unable to find
ROCm's `libamdhip64.so.7`. With `test_library_dirs` from the build JSON supplied
to the checker, all 249 documentation rows had zero disagreements (four unrelated
non-op table entries are reported unchecked). This test-only library lookup does
not alter the serving profile.

GPU kernel compilation and host emulation do not establish live GPU correctness,
speed, maximum-context prefill or image coexistence for the new engine. Historical
1.3 GPU evidence remains historical. Both running inference processes and their
allocated state remain untouched throughout this update.

The Qwen alternative was downloaded on 2026-10-25 to
`models/qwen3.8-27b-dflash2-paro-m2xfp4/`. Its 19.64 GiB container matches the
publisher's SHA-256, and the updated metadata reader opens it successfully. See
[the download receipt](../models/qwen3.8-27b-dflash2-paro-m2xfp4/download.json).
About 16.5 GiB remained free afterward. It is not registered in the router or
loaded onto the GPU; no service restart was performed for the download.

The final merged host run passed 103 tests with one schema skip and no failures;
a targeted schema rerun with the configured ROCm directory passed, giving 104
distinct passing tests. Adapted snapshot, stale-identity/retirement, cancellation,
unwritten-prefix, grammar/temperature and auxiliary-profiling cases all ran.
The clean application run passed 33 inference/router tests and eight MCP tests.
See [the validation receipt](radiance-engine-update-validation.json).

Final state: `main` is rebased; the next-load profile selects the new bundle.
Router PID 2068841 and Radiance PID 2076399 are unchanged. The live 1.3.0 process
still has its full 262144-token allocation and original KV groups. No service
restart, model unload or router reload was performed.

Subsequent catalog activation on 2026-10-25 was explicitly authorized by the user.
SIGHUP preserved router PID 2068841, activated all 20 services including Qwen,
and retired the resident backends, discarding their KV. The unchanged-PID/KV
receipts above describe the earlier engine update, before this separate reload.
See [catalog activation evidence](llama-swap-qwen-catalog-validation.json).
