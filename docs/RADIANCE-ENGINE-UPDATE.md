# Radiance engine update

## Target and current progress

Build Radiance 1.12.0 (upstream `248ecf5`) with model-required M2XFP4 support from
`hugypufy/radiance` (`ea09085`, plus packer verification fix `f415103`). M2XFP4
is not in upstream main at this revision. The three additive kernel registration
conflicts were resolved by retaining both newer upstream rows and the new M2 rows.
The patch and exact source tree are pinned in `deploy/radiance-update/build.json`.
No model weights are downloaded as part of this update.

- [x] Fetch upstream and required model-format implementation.
- [x] Preserve all local history at `backup/pre-radiance-update-20261025`.
- [x] Integrate M2XFP4 onto upstream 1.12 in an isolated worktree.
- [ ] Build the GPU-capable engine and run host tests, including M2XFP4 emulation.
- [ ] Stage the profile for the next ordinary backend load, retain explicit rollback.
- [ ] Record validation and deployment boundaries; do not restart resident inference.

## Why the application branch was not rebased

A rebase of all 32 local commits was attempted in the isolated worktree. It stopped
at the Radiance 1.3 optimization patch (`8844a3f`) with 31 conflicts across the
scheduler, sampler, prefix/cache handling, ABI and kernel code. These are semantic
changes, not merely line moves. Forcing a resolution would risk losing either
upstream correctness fixes or the locally measured optimizations.

The rebase was aborted. `main`, all Python model/workflow/MCP code, configuration,
experiment evidence and the dirty runtime log remain intact. The backup branch
preserves the exact pre-update history. The newer engine is built separately,
without overwriting the 1.3 executable/plugin bundle or unmapping resident KV.
Porting/revalidating the old custom C++ optimizations is separate work; the 1.12
bundle does not claim to contain them or inherit their performance results.

## Reproducible build

`deploy/radiance-update/build.json` owns source revision/tree, patch digest,
compiler/library paths, gfx1201 target, build location, build/test job counts and
host-test CPU budget scale. The patch
contains the integrated model author's runtime/packer support, so reproducing
it does not depend on a mutable remote feature branch.

```sh
python3 scripts/build-radiance-update.py --check
python3 scripts/build-radiance-update.py
```

The helper prepares an isolated Git worktree if absent, verifies the exact tree,
builds the engine, and runs upstream's host-only `fast` test tier. It does not
restart services or replace the existing `build/bin` and `build/radiance_home`.
The source worktree is `build/upstream-update`, the new bundle is
`build/radiance-1.12-m2xfp`, and `update/radiance-1.12-m2xfp` retains the integrated
engine commits. Imported model-author runbook files describe that author's host,
not this host's configuration.

## Validation boundaries

GPU kernel compilation and host emulation are distinct from live GPU inference.
The new alternative model is not downloaded yet. After the disk expansion,
35.6 GiB is free, enough for its 19.64 GiB container with about 15.9 GiB remaining.
Do not claim its serving capacity, speed, image coexistence or full-window prefill
from build results. A model load/restart discards the old process's KV cache.

The staged profile preserves the existing context (`0` = training limit), 6144 MiB
headroom, FP8 KV, one sequence, queue bound 5, max-n 1 and medium reasoning. It
explicitly pins eight recurrent-checkpoint slots at interval 2048, matching the
old defaults; upstream 1.12 otherwise auto-sizes that host store. The new CLI's
help exposes all 15 flags used by the profile. `radiance-swift-1.3.json` retains
the complete original command/environment for rollback; `radiance-swift-1.12.json`
is the separately prepared replacement. No active profile was changed while the
build was incomplete.

Host tests run serially with upstream's supported `RAD_TEST_CPU_BUDGET_SCALE=2`,
derived from `test_cpu_budget_scale` in the build JSON. On this host, the GGML
quantizer passes all 396 checks but spends about 34 CPU-seconds against an upstream
25-second default. The initial parallel run also tripped grammar/scanner timing
checks; those passed serially. No numerical assertion, tolerance, or test selection
was weakened. The `ops_doc` schema/documentation test can skip when a required plugin cannot
be inspected; any skip remains visible in validation counts.
