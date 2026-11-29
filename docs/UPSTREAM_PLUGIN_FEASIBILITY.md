# Radium on upstream Radiance instead of a hard fork: feasibility

2026-11-29. A read-only study: radium (`main`, 726 commits since the split at `b4c04b604`) against
upstream Radiance (`origin/main`, 383 commits since, release 2.3.0). Question: can radium's own work,
mainly the memory management and the manager, be re-expressed as a plugin on current upstream with
minimal patches to its core, dropping everything MXFP4 / M2XFP4? Nothing was ported, built or run;
patch sizes are estimates from file sizes and touch points. Claims marked *checked* were re-read in
the code after the study.

## Verdict

**Partly feasible, but not as a plugin.** Upstream's plugin ABI has three kinds, kernel library,
architecture and quantiser (`abi/rad_abi.h:27` at origin/main, *checked*), and no hook for memory,
lifecycle, the server or admin routes. Memory work and the engine side of the manager can only be a
carried patch set against core internals, which have no stable ABI.

Since the split upstream has also built its own in-process answer to most of what radium wants to
keep: `core/fleet/*` and `core/device/paging.cpp` (`docs/MULTIMODEL.md`; neither existed at the
split, *checked*). It is one process holding many engines, and it explicitly rejects one process a
model (MULTIMODEL §3.1, *checked*). It already covers VRAM arbitration and eviction policy, partial
park and restore with weights refilled from the container, a host-RAM ledger, idle TTL, routing by
model, auth, holding requests while a model loads, admin load / park / unload, and hot reload.

So there are two real routes:

- **(A) Adopt upstream's fleet.** Keep `radiance-manager` as an out-of-tree front and supervisor of
  one upstream process, through upstream's existing admin routes. Carry a small core patch, about
  1.5-3k lines, for the two things radium has and upstream lacks: **KV that survives a park** and
  **KV that survives a restart** (the hot cache).
- **(B) Keep one process a model**, with upstream's engine as the worker. Doable, but a larger patch
  (about 3-5k lines in upstream's busiest files), a rewrite of the manager's arbiter at coarser
  granularity, and it runs against upstream's design.

Either route has costs outside memory and manager; the largest is that every production model but
the three upscalers is MXFP4 or M2XFP4, the image generators included, and would have to be
re-converted and re-benchmarked. Upstream refuses block FP8 as well. The full accounting, feature by
feature with the ongoing cost, is [MINIMAL_FORK_EFFORT.md](MINIMAL_FORK_EFFORT.md).

## What radium changed (code only; the total diff is mostly results and model data)

| Group | Size | Class |
|---|---|---|
| `core/mempress/` | 32 files, +7,806, all new | memory |
| `core/engine_mem.cpp` | +1,492, new | memory |
| `core/mem/` (elastic KV chunks, prefix, kvtier host store, pools) | 12 files, +1,357 / -290 | memory |
| memory parts of `engine_bringup.cpp`, `engine.cpp`, `core/device/`, scheduler hooks, `/admin/mem*`, about 140 `mem-*` options | about 3-4k | memory, entangled |
| host-pin budget (`mp::pin` / `mp::unpin`) | about 110 call sites in about 20 files | memory, cross-cutting |
| `manager/` (Rust) | 62 files, +25,868 (13.6k source, 3.4k tests) | manager |
| `core/manager_protocol.h` | 192 | manager contract |
| `tests/mempress_*`, `manager_*` | 4.6k | tests |
| MXFP4 / M2XFP4 kernels, quantisers, LoRA path | about 1.8k by file name, plus scattered | droppable |
| GGUF serving (`r4d_gemm_gguf.hip`, layout, planes, plugin branch) | about 1.5k | GGUF |
| other core: image pipelines, LoRA, sampler and text features, forest scheduling | 86 files, +9,226 | other, no plugin path |
| radium-only or changed architectures (inkling2loop, mossimage, krea2, muse_glimmer, esrgan, flux2, qwenimage21) | +4,565 | pluggable, ABI 40 -> 45 |

## What upstream offers

- **Plugins**: kernels, architectures, quantisers (`docs/PLUGIN.md`, `core/plugin/loader.cpp`).
- **A seam for VRAM**: `core/fleet/broker.h`, `class VramBroker` (`grant`, `host_room`, `flex_grow`,
  ...; *checked*), installed with `Engine::set_broker`, only when more than one model is configured.
  One commit since the split: stable. The natural place for a broker that forwards to a manager.
- **Engine control**: `Engine::park(drain_ms, PageOut, ...)` (partial, per card), `unpark`,
  `release_host_spare`, `flex_release`, `request_stop` (`core/engine.h`); the paging API in
  `core/device/paging.cpp`.
- **Admin routes**: `GET /admin/fleet`, `POST /admin/models/:name/{load,park,unload,pin,unpin}`,
  `POST /admin/reload`, `/health?model=`.
- **Policy**: `core/fleet/policy.h` (priority, idle / restore time, pins, groups).
- **Configuration**: YAML only; `core/main.cpp` takes `--config`, `--check`, `--help` (*checked*).
  New engine options become YAML keys automatically.
- **KV is not kept**: `Engine::park` resets the prefix cache (`core/engine.cpp:496`, *checked*), and
  there is no disk tier. A parked, unloaded or restarted model loses its conversations. MULTIMODEL
  lists keeping them through a park as not done.

## Feature by feature

| Radium feature | Out of tree as it is | Needs a core patch | Superseded upstream | Dropped |
|---|---|---|---|---|
| VRAM arbitration between models | - | (B): about 200-400 lines through `VramBroker`, plus hooks for LoRA and restore claims | yes: fleet ledger and policy | - |
| Fine-grained park orders | - | (B): about 200-400 | mostly: partial park, `flex_release` | - |
| Weight park / restore, RAM layer copies, spill | - | deep in `paging.cpp` if manager-owned RAM copies are kept (about 300-500) | yes: refill from the container | - |
| **KV survives a park** | - | **yes, about 100-300** (upstream lists it as not done; may be upstreamable) | no | - |
| **Hot cache: KV across exit and restart** | manager side exists | **yes, about 1.5-2k** (about 1.4k portable new files, 300-600 lines of edits in low-churn files) | no | - |
| Host-RAM pool, host store, host claims | manager pool code exists | (B) only | yes: `memory.host-mib`, `host_room` | - |
| Driver workarounds (flush, settle) | - | - | yes: `dev_settle_maps` | - |
| dma-buf VRAM blocks (phase 3e) | - | device layer | rejected by upstream's design | drop (**live in production**: `vram-blocks = on`; corrected 2026-11-29) |
| Extent report `/admin/mem` | - | (B): about 200-400 | partly: `/admin/fleet`, `/metrics` | - |
| Routing, keys file, `routes.toml`, LiteLLM, MCP, logs | **yes**, as a reverse proxy | - | partly | - |
| Hold requests during a start | yes | - | yes: `load-timeout`, keepalive | - |
| Start / stop / reload / rolling restart | yes, against the admin routes (A) | (B): worker command line, about 100-150 | yes | - |
| MXFP4 / M2XFP4 | - | - | IQ8R / IQR-V4 | dropped; production models need re-converting |
| GGUF serving | kernel library plugin | small (`ggml_planes.h`) | partly: upstream has its own GGUF kernels, without q4_K and iq4_xs | - |
| Radium-only architectures | **yes**, after the ABI port | - | - | - |

## Cost and risk

- **(A)**: about 1.5-3k lines, about 60% in new self-contained files; 8-12 upstream files touched,
  mostly low-churn (`mem/prefix.*`, `mem/kvtier.*`: 4-5 upstream commits since the split) plus small
  hunks in `engine.cpp` (23 commits). About 3k lines of the manager's Rust (arbiter, policy, VRAM,
  most of the pool) would be retired.
- **(B)**: about 3-5k lines over 15-25 touch points, including the high-churn files.
- **Against today**: the hard fork cannot take upstream changes at all; both sides rewrote the same
  files. Upstream moves fast (383 commits in 17 days).
- **One process means one fault kills every model.** Radium has crash isolation today. Upstream
  says a process exiting beside a busy card can reset it (MULTIMODEL §3.1); radium's `docs/MANAGER.md`
  §2 says process exit is the only VRAM release this driver always gets right. Not resolved here.
- **Swap latency: measured since, and not worse in steady state.** Upstream re-reads weights from
  the container only until its background host fill has run; after that a restore copies back from
  host memory at about 40 GiB/s, as radium's RAM layer copies do (`experiments/upstream-port`,
  2026-11-29). The study's "never copies weights" was wrong about the outcome.
- **Outside memory and manager**: re-quantising the production text models (radiance-swift,
  radiance-qwen-amd, radiance-glimmer, both Inkling entries, moss); porting radium-only
  architectures to ABI 45; about 9k lines of core features (image pipelines, LoRA, sampler, forest
  scheduling) with no plugin path; rewriting about 4.6k lines of memory tests.

## Not determined

- Swap and restore latency of upstream's fleet on this host against radium's RAM copies and hot cache.
- Whether upstream's card-reset claim on process exit applies to this host's kernel and firmware.
- Whether the fleet handles radium's image models and LoRA stacks the same way.
- Whether upstream's single API key covers radium's keys file.
- Whether upstream would take a "KV survives a park" or KV-persistence patch.
