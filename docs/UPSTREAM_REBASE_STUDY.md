# Radium onto upstream Radiance 2.4.1 as two projects: effort study

2026-12-01. A read-only study. Nothing was built, run, ported or measured for it; every figure
quoted from the card comes from an earlier measurement, cited. Line counts are from `wc -l` and
`git diff --stat`; patch sizes are estimates from reading the code at the touch points. Claims about
code not read are marked *(unread)*.

Trees: radium `main` at 71a36a54 (`/opt/radiance`); upstream 2.4.1 at fe12b49a
(`.claude/worktrees/upstream-2.4.1`, the `origin/main` commit). "2.3.0" is 3b13fd32.

Builds on, and does not repeat: [UPSTREAM_PLUGIN_FEASIBILITY.md](UPSTREAM_PLUGIN_FEASIBILITY.md),
[MINIMAL_FORK_EFFORT.md](MINIMAL_FORK_EFFORT.md), [KERNEL_CONVERGENCE.md](KERNEL_CONVERGENCE.md),
[CONFIG_CONVERGENCE.md](CONFIG_CONVERGENCE.md), [UPSTREAM_SYNC.md](UPSTREAM_SYNC.md),
`experiments/upstream-port/README.md`, the branch `radium-on-upstream` (one commit, 22 lines:
`--park-weights ram`).

## Verdict

- **Architecture: (a), the manager in front of one upstream process per model.** Each worker is an
  upstream process whose fleet holds one model, and the manager is its VRAM broker. Upstream already
  has the seam: `VramBroker` (`core/fleet/broker.h`). Since the split it has had one commit, and none
  from 2.3.0 to 2.4.1. Upstream's own executors also exist: partial park by bytes per card,
  `flex_release`, page-out with host copies, the background host fill. So radium's engine-side
  executors (`core/mempress/`, 7.8k lines, plus `core/engine_mem.cpp`, 1.5k) are **not carried**;
  they are replaced by upstream's.
- **Patch series to upstream core**:
  - minimum: about **1.7k lines**. That is about 1.0k in four new files and about 700 lines of
    edits in 9 upstream files.
  - with the hot cache and the admission wait room: about **3.9k lines**. That is about 2.9k new
    and about 1.0k of edits in 13 upstream files.
  - this is smaller than the 2.3.0 study's 3-5k for one process per model, because that estimate
    assumed radium's own executors would be carried.
- **The memory seam is not the expensive part.** These are:
  1. Every served model except the upscalers is re-converted, and Swift and Inkling lose speed
     unless radium's kernels and drafting go upstream. On the card, measured: Swift 136.9 -> about
     116 tok/s greedy; Inkling 239.6 -> 198.0 greedy.
  2. About 9k lines of radium's image and text features sit in core with no plugin path.
  3. Upstream released six times in 16 days.
- **Minimum viable cut**: about **35-40 focused agent-days**, roughly 7-9 weeks of calendar with card
  verification. Everything radium has: about 4-5 months (agent-days, not engineer-months).
- **Recommendation: do it in stages, gated by measurements.** First move the formats inside
  radium; radium now serves IQ8R and IQR at upstream's speed. Extract the manager into its own
  project. Then a two-week spike of the seam (U1-U4 below) on 2.4.1 with Swift alone. Decide on the
  full move only after the spike and one real upstream release rebased.

## What 2.4.1 changes in the earlier studies

| Earlier conclusion (2.3.0) | 2.4.1 | Effect |
|---|---|---|
| The memory seam is `VramBroker`, stable | Unchanged in 2.3.0..2.4.1 (`git log 3b13fd32..origin/main -- core/fleet/broker.h` is empty) | holds; the seam to build on |
| KV is lost at a park | Still so: `core/engine.cpp:502` `if (cfg_.prefix_cache) (void)sched_.reset_prefix_cache();`; `release_host_spare` documents the empty prefix cache after a park (`core/engine.h:149`) | holds; "KV survives a park" is still radium's to add |
| No KV across process exit | Still none. `core/kvstream/` is KV streaming (a ring over one allocation, `kvstream/plan.h`), not persistence. The kvtier header says "Nothing goes to disk" (`core/mem/kvtier.h`) | holds |
| Not determined: whether a park returns VRAM to the driver | By the code, yes. The fleet reads the driver's free figure (`Fleet::free_on`, `fleet.cpp:699`, `rad_dev_props().vram_free`) and waits for it to rise after a park (`wait_pages`, `fleet.cpp:925`). Its own room arithmetic depends on it | a process beside it would see the freed VRAM. **Not measured** across processes |
| Upstream gained since 2.3.0 | `scheduler.swap-hold` (19e4ae57), live `max-in-flight` caps, `pool:` virtual IDs, i4r/i6r KV caches, EXL3 plugins (`plugin/exl3*`, about 9k of the 10.6k lines in the churn below), control-vector slots | swap-hold and in-flight caps are fleet policy; under (a) the manager would have to do them itself |
| "Swift's Pi adapter does not load on IQ4R-L" (`experiments/swift-iq4r/README.md`) | Both trees now attach LoRA to weights in the fwht128 basis: radium `core/lora/lora.cpp:330` `set_fwht`, upstream `core/lora/lora.cpp:331` `accepts_fwht128_input` | likely resolved; **re-measure** Pi on IQ4R-L |
| Re-conversion is the largest cost and can only happen with the switch | Radium now serves IQ4R-L at upstream's speed (Swift test file 119.8 / 115.4 tok/s against upstream's 115.8 / 110.6), IQ8R-256 for Krea 2 with the fast LoRA paths, and IQ8R / IQ4R-L for MOSS (`results/krea2-iq8r`, `results/moss-formats`) | **the format move can be done inside radium first**, measured and taken back if needed, so that the engine switch changes no format |
| Upstream's fixed claim | `VramAsk::need` includes "one full-length context" (`broker.h:16`; `kv_one` in `mem/vram_budget.cpp:117`, the floor in `fleet/policy.cpp:175`) | new finding: upstream reserves a whole context per model; radium commits KV in 32 MiB chunks on demand. See the coverage table |

## 1. Inventory

Dispositions: **U** use upstream's as is; **P** thin patch to upstream core; **M** lives in the
manager project; **O** out-of-tree plugin or kernel library; **C** upstream contribution candidate
(carried as P or O until accepted); **D** drop.

### 1a. Memory management, piece by piece

| Radium piece (where) | Upstream 2.4.1 equivalent | Behaviour compared | Disposition |
|---|---|---|---|
| Cross-engine VRAM arbitration, one arbiter (`manager/src/arbiter.rs` 919, `policy.rs` 709; protocol `CLAIM/GRANT/REFUSE/DONE`) | Fleet ledger and `plan_room` / `make_room` (`core/fleet/policy.*`, `fleet.cpp:1113`), in-process | Upstream ranks victims by priority, then busy, then idle/restore. Radium uses rungs by memory class, the score idle/(restore+park+ε) and an anti-thrash hold. Upstream will park a busy lower-priority model and end its requests after `drain-timeout` (`engine.h:122`). Radium never parks a busy engine's layers; it yields (holds new requests until running ones finish) | **M**, with **P** for the broker (U2) |
| Rungs 0a/0b: slack (free KV chunks, state slots) | `Engine::flex_release(bytes, preempt=false)`: the free top of the cache past the claim (`engine.h:184`) | Upstream gives back only what lies past the claim, and the claim includes a full context. Radium's KV pool is elastic from zero | **U** (flex_release as the executor); the full-context floor is a difference to accept or patch |
| Rung 1: idle KV parked to host (HostStore, `core/mem` elastic chunks) | kvtier copy-on-idle into a host tier, VRAM copy freed on demand (`core/mem/kvtier.h`, `--prefix-cache-mib`); flex_release takes prefix entries | The same idea, in the cache itself. Upstream copies at once, so it needs no pressure level | **U** |
| Rung 2: request-scoped conditioning dropped (qwen `kv_cond`) | none separately; a park pages it out | minor | **D** |
| Rung 3a: layer groups, deepest first, partial | `Engine::park(drain, PageOut{want per card})`, partial and repeatable ("parked in part", `fleet.cpp:1357`) | Same granularity in bytes. Upstream stops the model taking requests during any park, as radium does for its layer park of an idle engine. Upstream's page-out order *(unread: `dev_page_out`, `core/device/paging.cpp:514`)* | **U** for the mechanism |
| **KV survives a park** (radium never discards the pool) | No: the park resets the prefix cache | upstream loses every conversation at every park | **P + C** (U4) |
| RAM copies of parked layers (`x_weights`, pool chunks; 15.8 GiB copied back in 0.40 s) | Host copies at the park, or a background host fill after it, then copy-back (`Engine::fill_host`, `engine.h:155`); 6.88 GiB in 0.17 s measured (`experiments/upstream-port`) | same speed once filled; upstream's first restore within seconds of a first park reads the container | **U** |
| Last-resort disk copies of weights (`mem-weights-spill-max-gib`) | `memory.disk-tier`; a park that would write past the model's own load time unloads instead (`fleet.cpp:1383`) | equivalent | **U** |
| Hot cache: KV across a worker's exit, held in manager memfds (`core/mempress/kvsave.*` 1.4k, `x_kvsave.cpp` 573; `manager/src/kvsave.rs`, `pool.rs`) | none | 32K-token turn 2 after a restart: TTFT 1.48-2.73 s against 10.7-13.8 s cold (`docs/MEMORY_PRESSURE.md`, Stage O-9 notes); Swift 51,200 tokens restored, TTFT 0.95 s (`docs/MANAGER.md` §7) | **M** (holding, handoff) + **P** (save and adopt in the engine, U5) |
| Host-RAM pool, pre-faulted memfd chunks (`pool.rs` 964) | `memory.host-mib` budget, `host_room` / `host_pools_room` / `host_margin` on the broker (`broker.h:42-55`), `kHostFloor` 8 GiB (`fleet.cpp:342`) | Radium has one accountant across processes and pins at 0.04 s/GiB on pre-faulted pages, against 0.25-2 s/GiB on fresh ones (MANAGER §7.2). Upstream has one budget for its own process | **M** for the hot-cache chunks; host claims through the broker's host hooks (U2); engine pins from manager chunks optional (U7) |
| Host claims `HOST_CLAIM/HOST_DONE` (protocol 19) | `VramBroker::host_room` and friends | the same seam | **P** (inside U2) |
| Rung H4: stop an idle worker under host pressure | fleet unloads parked models to make host room (`make_host_room`, `fleet.cpp:1717`) | in-process | **M** (SIGTERM to the worker) |
| Pressure levels pushed to engines (`PRESSURE` line) | not needed: kvtier copies on idle without a level | radium uses the level only to decide copy-on-idle and slack decommit | **D** |
| VRAM blocks owned by the manager, dma-buf (phase 3e, `vram.rs` 532; live on Swift) | none; contrary to the design | Swift restart ready in 1.5 s against 10.6-12.6 s, first answer 2.38 s against 11-14 s (MANAGER §12) | **D** at first; later **P** in the device layer if restarts stay frequent (U8) |
| Image arena: idle decommit (rung 0a) and per-request levels (`mem-arena-gen-levels`, `core/engine_gen_arena.cpp` 247) | arena sized for `image-gen-max-pixels` at load; a park pages it out *(unread: whether before or after weights)* | krea2 committed 15.04 GiB of arena at max pixels before levels existed (MEMORY_PRESSURE implementation notes) | postpone; **P** (U9) only if measured co-residency needs it |
| Elastic KV commit (32 MiB chunks, `mem-kv-commit-ahead-chunks`) | fixed claim includes one full-length context; flex grows past it | Inkling at 262,144 tokens holds 11 GiB of bf16 KV (radiance.conf comment). Upstream counts that much as fixed; radium only what is used | accept and lower `max-model-len` where needed, or **P** later (not estimated) |
| Driver workarounds (unmap flush, commit settle) | `dev_settle_maps` after every remap (`core/device/dispatch.cpp:599`, `paging.cpp` 12 call sites) | upstream does its own | **U** |
| Calibration (`runtime/mem/calib.json`) | measured `load_s`, `restore_s`, `trip_s` per model in the fleet | different | **D** (the manager learns from the worker's reported times) |
| Never strip a busy model; yield | swap-hold, the residency quantum (5-30 s, `in_quantum`, `fleet.cpp:1244`), priority preemption | different policies | **M** (the manager keeps its own) |

### 1b. Manager functions

| Function (`manager/src`) | Upstream | Disposition |
|---|---|---|
| Supervision: fork/exec, PDEATHSIG, ports, logs, `/logs`, `/running` (`manager.rs` 2157, `logs.rs`) | none across processes | **M** as is |
| Routing, keys file, `routes.toml` presets (fixed-sampling IDs, LoRA-profile IDs), aliases, `/v1/models` listing and capabilities (`routing.rs`, `routes_file.rs`, `config.rs`) | the Front: aliases, `pool:` IDs, one API key (`fleet/config.cpp:41`) | **M** |
| Holding requests during a start; 503 + Retry-After | the Front's lease with SSE keepalive while loading (`front.cpp:928`) | **M**. With one model a process, upstream's own hold only covers the worker's start |
| Reload with per-worker option fingerprints; rolling restart | `/admin/reload`, SIGHUP, in-process | **M**. The fingerprint uses `radiance --print-config`, which upstream lacks (`core/main.cpp`: `--config`, `--check`, `--help`): add it in U1, or fingerprint the generated YAML |
| Configuration: reads `radiance.conf`, resolves engine options | YAML only | **M**: the manager writes each worker's YAML from its sections (see §2) |
| Arbiter, policy, extent mirror (`arbiter.rs`, `policy.rs`) | in-process fleet | **M**, re-pointed at upstream's units (P1.3) |
| Pool, hot cache (`pool.rs`, `kvsave.rs`) | none | **M** |
| VRAM ledger (`vram.rs`) | none | **M**, gated off until U8 exists |
| LiteLLM compatibility, MCP adapter (`litellm.rs`, `mcp.rs`) | none | **M** as is |
| Metrics (`metrics.rs`) | `/metrics` per process | **M** |
| Krea 2 Lab (`experiments.rs` and `experiments/`, about 4.3k lines; engine route `/admin/experiments/image`) | none | **M**, with an engine-side route to carry as **P**/**O**, or **D** |
| Contract `core/manager_protocol.h` mirrored in `protocol.rs` (version 19) | none | a contract **owned by the manager project**, vendored into the patch series (U1) |

### 1c. Formats and kernels

| Radium | Upstream 2.4.1 | Disposition |
|---|---|---|
| MXFP4 / M2XFP4 dense GEMMs, producers, MoE (`r4d_gemm_m2xfp4a8_*`, `r4d_gemm_mxfp4a8_gated`, `r4d_m2xfp4.h`, the fp8 halves) | refused (format dropped; only an ERNIE MXFP4 MoE row family, `UPSTREAM_SYNC.md`) | **D** after re-conversion. Keeping them would take an **O** kernel library plus format/loader patches, against the "lightly patched" aim |
| Block FP8, `attn-prefill-fp8` (+20% Swift prefill at 221K tokens) | retired | **D** (prefill regression accepted) or **C** |
| fp8 and packed KV caches (`fp8`, `fp8_v4`, `k6_v4`; 113 rows) | `i8`, `i4r`, `i6r` | **U** (`i8` for Swift; i4r/i6r if capacity is wanted) |
| GGUF served as stored (q4_K, q5_K, q6_K, q8_0, iq4_xs: `r4d_gemm_gguf.hip` 1065, `r4d_gguf_layout.cpp`) | imports every type, serves some as stored (`arch/bailing_hybrid_gguf_*`) | **O** / **C**; not used by any served model (postpone) |
| IQ8R-256, IQR-V4 (taken from upstream this week) | the same, upstream's | **U** |
| Fused tree GDN kernel (radium's own `gdn_conv_recurrent_update_had_tree`, 50.7 us against upstream's 53.8; it replays the previous step's path) | `gdn_conv_recurrent_update_had_tree` without the replay | **C**, with the core's replay (tree drafting row below) |
| Chained-launch coverage, chain-wait fixes | upstream's | **U** |
| LoRA / LoKr kernels: `krea2_lora_gemm`, `krea2_lokr_mx` (MXFP4), `krea2_lokr_i8` (int8, `core/lora/int8.*`) | generic LoRA/LoHa/LoKr on rotated inputs (`core/lora/adapter.h:47`, `lora.cpp:331`) | MXFP4 paths **D**; int8 fast path **C** (it halves the stack's denoise on IQ8R: 19.76 -> 10.17 s) |
| Inkling v1 ops, `r4d_inkling_*.cuh` (front, DSpark, tree), `gemm_int4`, ParoQuant, Givens rotations | upstream's `inkling2` uses `attn_paged_rel` and its own ops | **O** with the Inkling plugin, or **D** (see 1e) |
| GPTQ factor on the GPU, calibration taps | upstream's CalibFull (CPU factor) | **C** |

### 1d. Drafting

| Radium | Upstream 2.4.1 | Disposition |
|---|---|---|
| DFlash2 under a draft tree with a probability floor (`draft-tree`, `draft-tree-floor`); n-gram before the tree (`draft-ngram-first`) | DFlash2 with a 15-node tree on Qwen (`num-speculative-tokens: 15`), adaptive window, suffix and hybrid drafters (29 `draft-*` options) | Qwen: **U** (upstream 115.8 against radium 119.8 tok/s on the same file, 3% behind). Inkling: radium's tree measured +5% at temperature 1, +17% greedy over upstream's best (`experiments/inkling-dflash2`): **O** with the Inkling plugin, or **D** and accept the loss |
| DSpark drafter (Inkling) | refused | **D** (DFlash2 replaced it in production on 2026-11-30) |
| Turn-snapshot ring (`checkpoint-turn-ring`) | `history_end` snapshots, `sweep_dead` | **U** (re-measure Swift's multi-turn hits) |

### 1e. Adapters

| Radium | Upstream | Disposition |
|---|---|---|
| Text runtime LoRA (Swift Pi as an extra served name) | `--lora NAME=PATH` serves a PEFT dir as model NAME (`config.cpp:155`) | **U**; re-verify on IQ4R-L |
| Image LoRA stacks, named profiles (`lora.conf`, `core/gen/lora_conf.*`, `lora_profiles.*`), `image-edit-lora*` | per-request adapters | **M**: the manager expands a profile into the request's adapter list *(unread: upstream's per-request image adapter field)*; **D** for `lora.conf` reload in the engine |
| Exact LoKr with wide W2 factors (two rotation blocks for 1728-column factors) | LoKr, truncated per MINIMAL_FORK_EFFORT *(not re-read for 2.4.1)* | **C** |
| `lora-fast` int8 paths | none | **C**, see 1c |
| Merged LoRA for Inkling nofilter (a second whole model) | runtime LoRA on Inkling *(unread whether upstream's inkling2 binds one)* | **U** if it binds: one process instead of two |

### 1f. Model plugins (`arch/`)

| Plugin | Upstream | Distance | Disposition |
|---|---|---|---|
| `qwen35_fp8` (Swift, qwen-amd) | same name | 678 diff lines; radium adds MXFP4 paths, tree replay, LoRA | **U** with the tree replay as **C** |
| `inkling2loop` (1,803 lines + kernels) | `inkling2` (2,591) + `inkling2_dflash2.h` | different plugins on the same model | **U** upstream's first; **O** port of radium's tree to `inkling2` if the 5-17% matter |
| `muse_glimmer` (437; GGUF-derived, fp8 helpers) | `museglimmer` (bf16), `museglimmer_ct` (w4a8, w5a8 asym, IQ8R, IQR-V4), `museglimmer/dflash2.h` | upstream covers more formats | **U**, **D** radium's |
| `krea2` (1,896) | `krea2` (1,778), its own edit path (Qwen3-VL reference encoder) | 1,260 diff lines; radium adds `identity_edit`, `kroma_enhance`, external auxiliaries | **O** fork of upstream's plugin carrying radium's modes, plus core hooks (1g); **C** where upstream will take them |
| `mossimage` (970) | `mossimage` (1,745): text encoder and FLUX.2 VAE in the engine, int8 DiT | rewritten on both sides (2,356 diff lines); radium serves IQR and decodes off the card | **U** upstream's; VRAM of its in-engine Qwen3.5-9B encoder is the open question |
| `qwenimage21` (1,418) | `qwenimage21` (1,334), bf16 / block-fp8 / IQ8R | 402 diff lines | **U**; radium's ComfyUI-exact pipeline (`core/gen/qwen_*`) is core, see 1g |
| `esrgan` (778 + `core/gen/esrgan_*`, `upscale_driver.*`) | none | new generator kind | **O** + small **P**, **C** |
| `flux2` (360: an offline contract, not executable, per its README) | `flux3`, `flux3distilled` | none served | **D** |
| Shared helpers `arch/common` | 52 files differ; upstream 30.5k lines against radium 22.9k | the real ABI distance (1h) | **U** upstream's |

### 1g. Server, API and core features with no plugin path

| Feature (where) | Upstream | Disposition |
|---|---|---|
| Admission wait room: `max-waiting-requests`, `admission-policy wait` (fair) | 429 past the queue (`oai.cpp:217` `err_overloaded`) | **P + C** (U6). Today's manager limit is queued + waiting |
| Critic lane (`critic-concurrency`) | none | **D** unless a client uses it *(not checked)* |
| Loop guard, thinking wrap-up, strict tool grammar (`tool-strict-level`) | none of the three options (`core/config.cpp` grep) | **P/C** each, or **D**; production sets `loop-guard = end_thinking` and `thinking-wrapup = on` for text |
| Reasoning-effort `none`/`minimal` semantics | passed through to the template | **U** (behaviour change for clients that send `none`) |
| Remote text encoder and VAE (`image-encoder-url`, `image-vae-url`, `core/gen/provider_*`, `krea_aux`, `moss_aux`) | in-engine encoders | **P/O**: saves VRAM on the card; keep only if the in-engine encoders do not fit beside Swift *(their VRAM not measured)* |
| On-card VAE decode with the plain or 2x decoder (`image-decode local`) | in-engine VAE | **U** |
| Krea 2 identity edit, Kroma enhance (`core/gen/krea_edit.*`, `kroma_enhance.*`) | no | with the krea2 **O** plugin + **P** hooks in `core/gen` |
| Staged resolution (`image-gen-stages`, off in production) | no | **D** |
| Qwen-Image ComfyUI schedule and noise (`core/gen/qwen_comfy_schedule.h`, `qwen_torch_noise.*`) | upstream's sampler | **D** unless picture parity with ComfyUI is required |
| Layout cache (`layout-cache`, off in production) | none | **D** |
| `model-meta` overrides in config | container metadata | **D** (bake into the containers) |
| `/admin/mem` extents report | `/admin/fleet`, `/metrics` | **P** (U3, upstream-shaped) |

### 1h. Tools and tests

| Item | Disposition |
|---|---|
| `tools/vmem-share-probe`, `tools/hsa-ipc-probe`, `vram_release_probe.hip`, `vmem_alias_repro.cpp` | **M** (with U8) or **D** |
| `tools/rad_pack_m2xfp4.py`, `stage_*_quark.py`, `inkling_dspark_weights.py` | **D** with the formats |
| `rad_membench.cpp`, `scripts/radiance-capacity.py`, `scripts/helper`, `scripts/lora-profile.py` | **M** (rewritten against `/manager/status` and `/admin/fleet`) |
| `scripts/gen-defaults-conf.py`, `radiance.defaults.conf` | **M** for `[manager]`; engine defaults come from upstream's option table |
| Memory tests `tests/mempress_*`, `manager_protocol_test.cpp` (about 4.6k) | **D** with the executors; new tests for U1-U5 |
| Manager tests (`manager/tests/e2e.rs`, `router_ported.rs`, `fake_worker.rs` 906) | **M**; the fake worker learns the new routes |

## 2. The seam between the two projects

### What exists in upstream to build on

- **The broker.** `Engine::set_broker` (`engine.h:109`). The engine asks for its startup claim
  (`grant`), runtime KV growth (`flex_grow` / `flex_done`), host memory (`host_room`,
  `host_pools_room`, `host_margin`). That is the same set of questions radium's engine asks the
  manager (startup, carve, regrow, host claim). Only the restore claim differs: in upstream the
  fleet, not the engine, makes room before `unpark`.
- **Every process runs the fleet**, even for one model (`core/main.cpp:66`
  `return rad::fleet::run(fleet)`). The fleet installs a broker only with more than one model:
  `bool use_broker() const { return models_.size() > 1; }` (`fleet.cpp:581`).
- **Orders.** `POST /admin/models/:name/park|unload|load` (`fleet.cpp:3056`). The admin park is
  whole (`park(*m, {}, ...)`); the internal `Fleet::park` takes bytes per card. `flex_release` has
  no route.
- **Executors.** `Engine::park/unpark/unpark_live/fill_host/flex_release/release_host_spare`
  (`engine.h:122-190`); the paging layer `core/device/paging.cpp` (1,660 lines).

### (a) Manager in front of one-model upstream processes, the manager the broker

Each worker is `radiance --config <generated>.yaml` with one model. The patch makes a linked
one-model fleet use an external broker, so the fleet's own policy has nothing to decide and the
manager stays the only arbiter (AGENTS.md's rule holds).

What upstream core must expose, and the patch series:

| WP | What | Files | Lines (est.) |
|---|---|---|---|
| U1 | Contract and handshake. `--protocol-version` answered before the config is read; a `manager:` YAML block (or `x-radium-manager`, which upstream's reader already skips) carrying the control fd, adopt-chunk count and VRAM reserve; `--print-config` for the fingerprint | new `core/manager_protocol.h` (about 200, vendored from the manager project); `core/main.cpp` (+30); `core/fleet/config.{h,cpp}` (+40) | about 270 |
| U2 | External broker. A `VramBroker` over the control socket: `grant` -> `CLAIM/GRANT/REFUSE/DONE`; `flex_grow` -> a runtime claim; `host_room` -> `HOST_CLAIM/HOST_DONE`. The fleet installs it when linked (the `use_broker()` condition). `unpark` asks it for the parked bytes before paging in. `Fleet::host_room()` defers to it. A dead link holds the worker to what it has, as today | new `core/fleet/manager_link.{h,cpp}` (about 600); `core/fleet/fleet.cpp` (+120-150) | about 750 |
| U3 | Orders and report. Admin park takes `{"want": {card: bytes}}`; a `flex_release` route; a `/admin/mem` report in upstream's units: flex bytes, pageable bytes per card (`dev_page_stats`), host copies, `restore_s` / `trip_s`, idle time, requests in flight. The epoch check on orders | `core/fleet/fleet.cpp` (+150); `core/engine.h` (+20 accessors); `manager_link.cpp` (+200) | about 370 |
| U4 | KV survives a park. Before the page-out, resident prefix entries are written to the kvtier host tier and evicted instead of reset; the host tier is kept across `release_host_spare` | `core/engine.cpp` (park path, +60); `core/mem/prefix.{h,cpp}` (+80); `core/mem/kvtier.{h,cpp}` (+80); `core/sched/scheduler.{h,cpp}` (+50) | 150-400; **C** (MULTIMODEL lists it as not done) |
| U5 | Hot cache. Save the prefix cache, kvtier host entries and linear-state snapshots into the manager's chunks at exit; adopt them at bring-up. The save header stays the contract's, so the manager's `kvsave.rs` is unchanged | new `core/mem/kvsave.{h,cpp}` (1.4-1.8k, a port of `core/mempress/kvsave.cpp` and `x_kvsave.cpp` onto upstream's prefix/kvtier/snapshot types); `core/engine.cpp` (+60); `core/engine_bringup.cpp` (+60) | 1.5-1.9k |
| U6 | Admission wait room (`max-waiting-requests`, fair order) | `core/sched/scheduler.cpp`, `core/server/oai.cpp`, `core/config.cpp` | about 300; **C** |
| U7 | (optional) host tier and page-out copies on the manager's pre-faulted chunks | `core/mem/hostarena.cpp`, `core/device/host.cpp`, `paging.cpp` | 200-400 |
| U8 | (postponed) weights pool on manager VRAM blocks | `core/device/aql.cpp` (5,212 lines, high churn), `paging.cpp`, `engine_bringup.cpp` | 600-900 |
| U9 | (postponed) generator arena levels and idle decommit | `core/engine_bringup.cpp`, `core/gen/*`, `mem/vram_budget.cpp` | 500-800 |

Minimum series U1-U4: about **1.7k lines**. New files: `manager_protocol.h`, `manager_link.{h,cpp}`.
Edits: `main.cpp`, `fleet/config.{h,cpp}`, `fleet/fleet.cpp`, `engine.{h,cpp}`, `mem/prefix.{h,cpp}`,
`mem/kvtier.{h,cpp}`, `sched/scheduler.{h,cpp}`. With U5 and U6: about **3.9k**, adding
`engine_bringup.cpp`, `oai.cpp`, `config.cpp` and `mem/kvsave.*`.

What the manager loses and gains under (a):

- **Kept**: process isolation; per-model rolling restart, each worker saving its KV; one arbiter;
  the hot cache; the host pool; the yield rule.
- **Lost**: VRAM blocks until U8 (restarts about 10 s slower on Swift); radium's elastic KV floor
  (upstream claims a full context); arena levels; manager-owned RAM copies (upstream's host fill
  replaces them at the same speed).
- **Not gained for free**: priority, pin, groups, swap-hold, preemption and `pool:` IDs are fleet
  policy and stay dormant in a one-model fleet. The manager would need its own (small, in
  `policy.rs`).
- **Gained**: upstream's executors and its engine as a whole: its kernels, drafters, formats, model
  families and fixes, at the cost of a rebase.

### (b) Manager as router and policy layer in front of one upstream fleet process

The manager routes, authenticates, runs MCP/LiteLLM/the Lab, supervises one process and holds the
hot cache. Upstream's fleet arbitrates; radium's preferences become fleet patches.

| Patch | Files | Lines (est.) |
|---|---|---|
| U1 (handshake, hot-cache fds) | as above | about 250 |
| U4 KV survives a park | as above | 150-400 |
| U5 hot cache for every engine of the process at its exit (a save per model into one chunk set) | as above, plus `fleet.cpp` stop path | 1.7-2.1k |
| Policy: never park a busy model, yield instead (a flag in `policy.cpp` / `leaves_before` and `make_room`) | `core/fleet/policy.cpp`, `fleet.cpp` | 50-150 |
| U6 admission wait room | as above | about 300 |

About **2.5-3.2k lines in 8-10 upstream files**, more of them in `fleet.cpp`, upstream's
fastest-moving multi-model file. The manager sheds `arbiter.rs`, `policy.rs`, `vram.rs`, most of
`pool.rs` and the claim half of `manager.rs`, about 3.5-4k lines of Rust.

- **Lost**: process isolation (one fault or one driver reset takes every model; upstream's in-process
  "marked failed and unloaded", MULTIMODEL.md, covers faults it catches, not a crash); per-model
  rolling restart. A new build restarts the whole process: every model reloads (Swift 10.6-12.6 s
  from files) and every image model goes cold at once.
- **Gained**: priority, pin, groups, swap-hold, the residency quantum, preemption by recompute,
  `unpark_live`, live in-flight caps, virtual pools, SSE keepalive, all maintained by upstream.

### (c) Hybrid

Two forms were considered:

- **Several fleet processes (say text and images), the manager arbitrating between them.** A
  multi-model fleet with an external broker has two arbiters: the fleet picks victims inside its
  process, the manager between processes. `make_room` would have to ask the manager for room
  another process holds, and the manager could not order a park inside a fleet without a second
  set of routes. That is the "second owner" AGENTS.md and MANAGER §14 rule out, and the hardest to
  rebase. Rejected.
- **(a) now, (b) later if upstream's fleet takes U4 and U5.** This keeps the option open: under
  (a) the patch is mostly new files, and U4/U5 are the same patches (b) needs. This is the
  recommended path.

### Churn, as the rebase measure

`git diff --stat 3b13fd32 origin/main` (2.3.0 -> 2.4.1, three days, 112 commits):

| Area | Lines changed | Under (a) touched by |
|---|---|---|
| `core/fleet` (3 files) | +304 / -40 (`fleet.cpp` 232) | U1, U2, U3 |
| `core/fleet/broker.h` | 0 (1 commit since the split) | the interface U2 implements |
| `core/main.cpp` | 0 | U1 |
| `core/mem` (7 files) | +356 / -27 (`prefix.cpp` 130, `vram_budget.cpp` 152, `kvtier` 33) | U4, U5 |
| `core/sched` (6 files) | +307 / -64 (`scheduler.cpp` 177) | U4, U6 |
| `core/device` (3 files) | +67 / -17 (`paging.cpp` 42) | U7, U8 |
| `core/engine.cpp` / `engine.h` | +215 / -34, +39 / -2 | U3, U4, U5 |
| `core/engine_bringup.cpp` | +336 / -49 | U5, U9 |
| `abi/` (8 files) | +451 / -8 (ABI 45 -> 46, additive) | out-of-tree plugins rebuild |
| `arch/common` (19 files) | +3,221 / -1,492 | out-of-tree plugins (krea2 fork, esrgan, Inkling) |
| `plugin/` | about 9.2k, EXL3 | none |

Since the split `fleet.cpp` has had 22 commits, `paging.cpp` 4, `main.cpp` + `fleet/config.cpp`
8. Expect a conflict in `fleet.cpp` or `engine.cpp` most releases. The minimum series would cost
about **0.5-1 day a release** to rebase and test, plus **0.5-1.5 days** of card re-qualification
of the served models. The out-of-tree plugins built on `arch/common` add 0.5-2 days when upstream
reshapes a helper they use. Upstream released 2.0.0, 2.1.0, 2.2.0, 2.3.0, 2.4.0 and 2.4.1 between
11-14 and 11-29; rebasing every second release is the realistic cadence.

### What upstream's fleet already covers, and what is radium's alone

| Covered by upstream 2.4.1 | Radium only | Does radium's still pay, given the fleet? |
|---|---|---|
| Whole and partial park by bytes; refill from host copies at about 40 GiB/s; disk tier; unload when parking costs more than a load | **KV survives a park** | Yes: without it every park re-prefills every conversation of that model; 32K tokens cost 10.7-13.8 s of prefill against a 0.1-1 s restore |
| Flex KV past the claim, given back first; copy-on-idle host tier for KV | **KV across a process exit (hot cache)** | Yes, and more under a rebase cadence: every upgrade is a restart (1.5-2.7 s against 10.7-13.8 s TTFT at 32K) |
| Host budget, host floor, host room for loads | **One host accountant across processes** (memfd pool, pre-faulted chunks) | Only under (a); needed there to avoid the OOM kills seen in November (MANAGER §7.2: krea2 OOM-killed twice) |
| Priority, pin, groups, swap-hold, quantum, preemption | **Never strip a busy model; yield** | A policy choice; cheap to keep in the manager |
| VRAM ledger, room planning across a card | **Elastic KV floor** (chunks on demand) | Matters for co-residency at 262K-token limits; workable by lowering `max-model-len`, not measured |
| Arena paged out with the model | **Arena levels, idle arena decommit** | Unknown: measure an idle upstream krea2's footprint first |
| Unmap flush, settle | **VRAM blocks across restarts** | Restart speed only (1.5 s against about 11 s on Swift); with the hot cache the user-visible cost is the load, not the conversations. Postpone |
| Process-wide fault handling in-process | **Process isolation** | Yes for radium's operation (per-model restarts, a crash in one plugin). Note the card wedge seen when engines with spinning kernels were killed: isolation does not protect against that |

### Pick: (a)

1. It is what the owner asked for (two projects, the manager the memory authority). It keeps the
   rule that the engine executes and reports.
2. The seam is upstream's own and is the most stable interface in its core. The patch is about 60%
   new files.
3. Radium's engine executors are retired, not carried: upstream's paging, flex and host fill do
   the same work at the same measured speed.
4. Process isolation and per-model rolling restarts stay, and they matter more when upstream ships
   every few days.
5. U4 and U5, the two patches with real user value, are shared with (b). If upstream accepts them,
   moving to (b) later is a manager change, not an engine one.

## 3. Format and model migration

Radium serves IQ8R, IQR-V4 and IQ4R-L itself now, so each row can be converted and measured
**on radium before** the engine switch.

| Model (served today) | Today | Target on upstream | Evidence | Notes |
|---|---|---|---|---|
| radiance-swift (Qwen3.8-27B abliterated, DFlash2 16-row block) | MXFP4, 15.8 GiB pool; 136.9 / 121.2 tok/s greedy / temp 1 (tree temp 1.5) | **IQ4R-L** (IQR-V4); upstream's stock file is 17.4 GiB | Upstream on the stock file: 115.8 / 110.6; radium 119.8 / 115.4 (`experiments/swift-iq4r`) | About -15% greedy and -9% at temperature 1 against production, partly the stock file's 8-row drafter. Needs the abliterated bf16 source and a 16-row drafter conversion *(whether upstream's DFlash2 takes a 16-row block: unread)*; Pi LoRA re-verified; `attn-prefill-fp8` lost |
| radiance-qwen-amd | AMD's Quark MXFP4 | none equivalent (the calibration cannot be reproduced) | MINIMAL_FORK_EFFORT | **Drop**, or a plain IQ4R-L Qwen3.8-27B (a near-duplicate of Swift) |
| radiance-glimmer (Muse Glimmer 30B, DFlash2) | Q5 as M2XFP4 | **IQ4R-V4** or w5a8 asym via `museglimmer_ct`, with upstream's `museglimmer/dflash2.h` | none measured | Re-convert on the card; speed and quality unmeasured |
| inkling-2-mini (x8, DFlash2 tree) | M2XFP4 experts (layers 20-23 8-bit); 147.5 / 239.6 tok/s | **IQ4R-V4** (upstream's published container) on upstream's `inkling2` | upstream best 140.8 / 198.0 on 2.3.0 (`experiments/inkling-dflash2`) | -5% / -17% unless radium's tree is ported (O, L) |
| inkling-2-mini-nofilter | the same with the Unbound v2 LoRA merged | merge on bf16 and convert, or a runtime LoRA on the same worker | none | A runtime LoRA would remove a whole model *(unread whether upstream's `inkling2` binds LoRA)* |
| krea2 (generate, identity edit, LoRA stacks) | MXFP4, 8.23 GB file, 13.6 GiB idle | **IQ8R-256** (measured), or IQ4R-L (untested) | IQ8R: 18.9 GiB idle, denoise 6.00 against 5.38 s, default stack 10.17 against 9.38 s with radium's int8 fast path; PSNR against bf16 24.9 against 17.9 dB (`results/krea2-iq8r`) | +5.3 GiB idle likely ends co-residency with Swift (17.4 GiB weights + KV floor). The identity edit, kroma enhance and the fast LoKr path are radium code: the krea2 O plugin |
| kroma, kroma-031 (krea2 arch, enhance mode) | MXFP4, 7.6 / 8.2 GB | IQ8R-256 (about 14 GB each, by krea2's ratio) or IQ4R-L | none | Needs the kroma bf16 source *(existence not checked)*; enhance mode is radium's |
| moss | M2XFP4, 3.34 GB, 4.55 GB idle, 34.0 s | **IQ4R-L** (3.51 GB, 4.51 GB idle, 34.9 s, 18.7 dB against M2XFP4's 12.0) | `results/moss-formats` | Measured on radium's plugin. Upstream's `mossimage` declares int8 DiT linears and runs the Qwen3.5-9B encoder and VAE on the card *(IQR on upstream's plugin: unread; encoder VRAM: unmeasured)* |
| qwen-image (2.1) | Quark MXFP4, 4.6 GB | IQ8R via upstream's `qwenimage21` | none | Upstream's sampler replaces radium's ComfyUI-exact pipeline; pictures change |
| esrgan-4x, realesrgan-x4plus, ultrasharp-4x | bf16 | unchanged containers | none needed | No upstream plugin: the esrgan O plugin and the upscale generator kind (P/C) |

**Plugins with no upstream counterpart**: `esrgan` (port needed), `inkling2loop` (upstream has
`inkling2`), `muse_glimmer` (upstream has `museglimmer[_ct]`), `flux2` (not executable; drop).

**ABI distance.** Radium is at ABI 41, upstream at 46. The headers differ little:

- `rad_builder.h`: 435 changed lines;
- `rad_runtime.h`: 125;
- `rad_spechub.h`: 73;
- `rad_abi.h`: 53;
- radium-only header: `rad_krea_rebalance.h`;
- upstream-only headers: 11 (MTP, UMT5, Wan, i4r KV, GDN anchor).

The distance is in `arch/common`: 52 files differ. A plugin present in both trees shows it.
`arch/krea2` differs in 1,260 lines of about 1,900; the changes are radium's modes and LoRA plus
upstream's encoding-aware `LinearQ` helpers in place of radium's `LinearFP8`. Porting a radium
plugin means rewriting it against upstream's helpers, not a header bump:

- krea2 modes onto upstream's krea2: L;
- esrgan: M (its kernels are generic);
- Inkling's tree into `inkling2`: L.

## 4. Effort

Sizes: S under a day of focused agent work plus verification; M 1-3 days; L about a week; XL
multi-week. Days in the totals are the midpoints.

### Project 1: radiance-manager

| WP | What | Size | Risk | Depends on |
|---|---|---|---|---|
| P1.1 | Own repository and build (cargo), CI with the fake worker, the contract as a versioned file the manager owns and the patch series vendors | S | low | - |
| P1.2 | Worker configuration: generate each worker's upstream YAML from `[model:NAME]` (or move the manager's own file to YAML with `x-radium-*` keys, CONFIG_CONVERGENCE §file format); fingerprint from the generated YAML or U1's `--print-config` | M | medium: about 95 radium-only engine options have no upstream key and must be dropped or mapped | U1 |
| P1.3 | Arbiter and policy re-pointed at U3's report: three classes (flex, pageable, pinned), orders as `flex_release` and partial park, exit as SIGTERM; scenario tests and the 3,000 generated fleets re-cut | L | medium-high: the policy's victim score and anti-thrash rules re-tuned on new units | U2, U3 |
| P1.4 | Retire the pressure push, the layer-copy chunk path and `vram.rs` (gated off); host claims through U2 | S-M | low | U2 |
| P1.5 | Router, keys, routes, MCP, LiteLLM, metrics: unchanged code, tests against the new fake worker | S | low | P1.1 |
| P1.6 | Priority / pin / swap-hold in `policy.rs` (optional; fleet parity) | M | low | P1.3 |
| P1.7 | Lab: carry the engine route as an O/P piece or drop | L or D | medium | krea2 O plugin |
| P1.8 | Deployment: unit, rolling restart against the upstream build tree, AGENTS.md and docs rewritten for two repositories | S | low | all |

### Project 2: patched upstream and plugins

| WP | What | Size | Risk | Depends on |
|---|---|---|---|---|
| U1 | Contract, handshake, flags (about 270 lines) | S | low | P1.1 |
| U2 | External broker (about 750) | M | medium: the restore claim moves from the fleet to the broker inside `fleet.cpp`'s unpark path | U1 |
| U3 | Orders and report (about 370) | M | medium | U2 |
| U4 | KV survives a park (150-400) | M | medium: hybrid models' linear-state snapshots must survive too *(snapshot store's park behaviour: partly read, `engine.h:149`)* | - |
| U5 | Hot cache save/adopt (1.5-1.9k) | L | medium-high: a new format over upstream's prefix structures, golden saves, lineage checks | U1, U4 |
| U6 | Admission wait room (about 300) | M | low | - |
| U7 | Host tier on manager chunks | M | medium | U2 |
| U8 | VRAM blocks | L+ | high (device layer, churn) | U2 |
| U9 | Arena levels | L | medium | measurement first |
| K1 | krea2 O plugin: upstream's krea2 plus identity edit, kroma enhance, external auxiliaries, int8 fast LoRA/LoKr; P hooks in `core/gen` | XL | high: the most core-coupled image code (`core/gen` +5.5k in radium) | - |
| K2 | esrgan O plugin + upscale generator kind | M-L | low | - |
| K3 | Inkling: serve upstream's `inkling2` (S); port radium's tree (L, optional) | S / L | medium | - |
| K4 | Text features: loop guard, thinking wrap-up, strict tools (P/C each) | M each | medium | - |
| K5 | GGUF kernel library | M | low | postpone |
| F1 | Swift IQ4R-L: abliterated source, GPTQ on the card, 16-row DFlash2, Pi LoRA, usecase-bench | M | medium (speed -9-15%) | - |
| F2 | Inkling x2 containers | S-M | low | - |
| F3 | Glimmer IQ4R-V4 / w5a8 + drafter | M | medium | - |
| F4 | krea2, kroma, kroma-031 conversions + quality pages | M-L | medium (VRAM, sources) | - |
| F5 | MOSS IQ4R-L (done on radium), Qwen-Image IQ8R | S-M | low | - |
| Q | Card re-qualification of the whole set on upstream: bytes, tok/s, pictures, alternations, OOM safety, a week of soak | L | medium | everything in the cut |

### Minimum viable cut

Production on patched upstream 2.4.x plus the manager, serving Swift, Inkling, Glimmer, MOSS,
Qwen-Image and krea2/kroma in upstream's plain generate path. The manager expands LoRA profiles
into per-request adapters.

| In the cut | Days |
|---|---|
| P1.1, P1.2, P1.3, P1.4, P1.5, P1.8 | 1 + 2 + 5 + 1.5 + 1 + 1 = 11.5 |
| U1, U2, U3, U4 | 1 + 3 + 2 + 2 = 8 |
| F1, F2, F3, F4 (IQ8R, the plain path), F5 | 2 + 1.5 + 2 + 3 + 1.5 = 10 |
| Q | 5 |
| **Total** | **about 35 days**; 35-40 with slippage, 7-9 weeks of calendar |

Postponed, with what production loses meanwhile:

- U5 hot cache: every upgrade re-prefills every conversation. Recommended first after the cut-over (L).
- U6 admission wait room: 429 past the queue instead of waiting.
- K1: krea2 identity edit, kroma enhance, the fast LoKr path. Identity edits and Kroma are unavailable,
  and the default stack runs on upstream's generic LoKr *(its speed unmeasured; radium's exact
  path was 19.76 s)*.
- K2: ESRGAN.
- K3 tree: Inkling -5% / -17%.
- K4 text features.
- U7-U9, P1.6, P1.7 (Lab), GGUF.
- The remote encoder offload. This is a risk, not just a postponement: if upstream's in-engine
  encoders do not fit beside Swift, it moves into the cut as a P patch (M-L).

Total for everything radium has today, the postponed items included: about **90-100 agent-days**
(4-5 months). This is consistent with MINIMAL_FORK_EFFORT's 4-7 months for adopting the fleet.

### What must be re-measured on the card

- Swift on upstream with the abliterated IQ4R-L and a 16-row drafter: tok/s, `usecase-bench`, Pi.
- Inkling on upstream's plugin, both variants; Glimmer's tok/s and benchmarks.
- Every image model on upstream: VRAM idle and peak with in-engine encoders, denoise times with the
  default stack, pictures against bf16.
- The manager's arbitration on upstream units: Swift/kroma/krea2 alternations (as in the Stage 5/6
  runs), co-residency with the full-context KV floor, the time of each park and restore, no OOM
  under the host-pressure scenarios.
- Cross-process VRAM return after an upstream park (the free figure seen by another process).
- KV surviving a park (U4) and a restart (U5): byte-identity against a never-parked control.
- A rebase of the series onto the next upstream release, timed.

### Unknowns behind the estimates

- `dev_page_out`'s chunk order and whether an idle generator's arena goes first *(unread)*.
- Upstream's per-request image adapter field and its LoKr speed *(unread / unmeasured)*.
- Whether upstream's `inkling2` binds a runtime LoRA, and whether its DFlash2 takes a 16-row block
  for Swift *(unread)*.
- The VRAM of upstream's in-engine text encoders for krea2, MOSS and Qwen-Image *(unmeasured)*.
- Whether the bf16 sources of the abliterated Swift and of kroma exist *(not checked)*.
- U5's size rests on radium's kvsave as the template; upstream's prefix and snapshot structures
  were read only at their headers.

## 5. Recommendation

**Do it, in stages, with two decision points.** The memory seam is now cheap. The cost and the
risk are in the models and the image stack.

Order:

1. **Formats first, inside radium.** Moving Swift, MOSS and the image models to upstream formats
   is reversible here and makes the engine switch format-neutral. It also settles the biggest open
   question: can production accept Swift at about 116-120 tok/s and the image models at
   IQ8R/IQ4R-L sizes?
2. **Manager extraction (P1.1, P1.5)** in parallel. It is valuable whatever is decided, and it
   formalises the contract.
3. **Seam spike: U1-U4 + P1.3 on upstream 2.4.1 with Swift alone** behind the extracted manager.
   Measure parks, restores, claims and KV across a park. Then rebase the series onto the next
   upstream release and time it. **Decision point 1**: go if the series stays near 1.7k lines and
   rebases in about a day.
4. Text models on upstream, then U5 (hot cache), then the cut-over of text. Images stay on radium
   workers meanwhile; the manager can run both engines during the transition if the contract
   allows it.
5. **Decision point 2**: images. Either upstream's plain krea2/MOSS/Qwen-Image plus the K1 plugin,
   or keep the image stack on radium longer.

First two weeks:

| Days | Work |
|---|---|
| 1-3 | F1 on radium: the abliterated Swift as IQ4R-L with a 16-row DFlash2 drafter, GPTQ on the card. Bench against production MXFP4 (tok/s, usecase-bench, Pi LoRA). F5: MOSS IQ4R-L into production on radium (already measured) |
| 3-5 | P1.1: the manager in its own repository with its contract file and CI; the fake worker keeps working against radium |
| 5-9 | U1 + U2 on a branch of upstream 2.4.1: handshake, external broker, one-model fleet linked to the manager; Swift's startup and runtime claims granted by the real manager |
| 9-12 | U3 + P1.3 minimal: partial park and flex orders, the report; a Swift / MOSS-on-radium alternation under the manager |
| 12-14 | U4: KV survives a park, byte-identity test; write up the measurements and the patch size for decision point 1 |

Reasons someone might reasonably decide against it:

- **Speed.** Swift loses about 9-15% and Inkling 5-17% on upstream's kernels and drafting until
  radium's fused tree kernel, tree replay and Inkling tree are accepted upstream or carried. Radium
  is currently ahead of upstream on both (`experiments/swift-iq4r`, `experiments/inkling-dflash2`).
- **VRAM.** 8-bit image models are 5 GiB larger (krea2 idle 18.9 against 13.6 GiB). Upstream claims a
  full context of KV per model and runs encoders on the card. Today's co-residency of Swift with an
  image model may end, and every image request would park Swift.
- **The image stack is radium's own.** Identity edit, kroma enhance, remote auxiliaries, LoRA
  stacks with fast int8 paths, ESRGAN and the Lab are about 9k lines of core and plugin code with no
  plugin path upstream. Carrying them turns "lightly patched" into a second fork, unless upstream
  accepts them.
- **A permanent tax.** Six releases in 16 days. Even the minimum series costs about 1-2.5 days a
  rebased release including card checks, and the out-of-tree plugins on `arch/common` add more.
- **Two designs for one job.** Under (a), upstream's fleet policy (priority, groups, swap-hold) sits
  unused and radium re-implements policy in Rust. Under (b), process isolation and per-model rolling
  restarts are given up. Neither is free.
- **What it buys may already be bought.** Radium already takes upstream's kernels and fixes
  selectively (UPSTREAM_SYNC.md) and serves upstream's formats. The remaining gains of switching are
  upstream's new model families and future features, which the current workflow can port as wanted.
