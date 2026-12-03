# Reconciliation plan: radium as a thin distribution of upstream Radiance

2026-12-03. A design, not a result: nothing was built, run or measured for it. Upstream facts were
read in the code at 2.4.1 (fe12b49a, `.claude/worktrees/upstream-2.4.1`; `origin/main` has no
commit after it). Speeds and sizes are quoted from earlier measurements, cited. Items marked
**unverified** are the plan's open risks and are what phase 0 measures.

It replaces the pick in [UPSTREAM_REBASE_STUDY.md](UPSTREAM_REBASE_STUDY.md) (the manager in front
of one upstream process a model) because the owner's constraints changed on 2026-12-03:

1. LoRA support is required.
2. MXFP4 stays for the models that still need it (image models; IQ4R-L did not look good there).
3. Layer-based offload to RAM, restored on demand, for switching between models that do not fit
   together.
4. MCP, the OpenAI image API and the other custom APIs stay.
5. Kernel work that measured faster than upstream's stays.
6. Threads in one process are an acceptable trade against one process a model.
7. Least maintenance: carried patches, independent layers, or both.

## The design in one paragraph

Stop maintaining an engine. Run **upstream's engine, unmodified where possible, as one process**
that holds every model (its fleet: threads, one card ledger, partial park to host RAM). Put
radium's own value in three places that upstream's churn barely touches: **out-of-tree plugins**
built against an installed upstream (`find_package(radiance)`), **a gateway process** that speaks
only upstream's public HTTP API, and **a short patch series** for the few things neither of those
can reach. Radium's `main` stops being a fork of the engine and becomes the repository of those
three plus the configuration.

## What changed the picture: three facts read in 2.4.1

The earlier studies assumed MXFP4 and image LoRA would have to be carried against upstream's core.
They do not:

| Fact | Where | Consequence |
|---|---|---|
| **Upstream still ships the dense MXFP4 kernels.** `gemm_mxfp4a8_nt_m64`, `_gemv`, `_gemv_wide`, `_decode`, `_decode_shortk`, `_tiled` and `moe_gemm_mxfp4a8` are rows of its libr4d; `LinearQ` still declares `mxfp4a8` from the container's encoding. They are kept for DFlash2 drafters and ERNIE's experts | `libr4d/r4d_rows.cpp:10092-10307`, `arch/common/rad_linear.h:1871-1991` | "MXFP4 is refused" is one helper, `linear_retired` (`rad_linear.h:1337`), called by each architecture plugin. The core, the container format and the kernels carry MXFP4. Keeping it for an image model is a change to that model's plugin, not to the core |
| **Upstream has image LoRA.** Per-request `loras` (names, strengths) and `<lora:name:w>` prompt tags on `/v1/images/generations` and `/edits`, a `lora-dir`, slots, LoRA / LoHa / LoKr / full deltas; `krea2`, `qwenimage21` and `mossimage` declare their LoRA module names | `core/server/loras.h`, `core/server/images.cpp:271`, `core/lora/adapter.h:47`, `arch/krea2/krea2.cpp:355` | Radium's `lora.conf` stacks reduce to a list the gateway writes into the request. Text LoRA is served as `"base:adapter"` (`docs/LORA-ROTATED.md`) |
| **A kernel library listed first overrides upstream's rows.** "Between plugins the hierarchy is absolute: the first plugin in `server.kernels` order with any matching kernel supplies it" | upstream `docs/PLUGIN.md` §2 | Radium's faster kernels live in their own library in front of libr4d. No patch to libr4d, and removing a row falls back to upstream's |

Already established (earlier studies): the fleet parks partially by bytes per card and restores
from host-RAM copies at radium's speed (6.88 GiB in 0.17 s, `experiments/upstream-port`); it
serves `/v1/images/generations`, `/v1/images/edits`, `/v1/messages`, `/v1/responses`; it has no
MCP, one API key, no presets.

## Requirement by requirement

| Requirement | How it is met | Carried by radium |
|---|---|---|
| LoRA, text | upstream: `lora:` in YAML, served as `base:adapter`; attaches on rotated (fwht128) weights | nothing. Swift's Pi adapter on IQ4R-L: **unverified** on upstream |
| LoRA, image, per request | upstream: `loras` field, `lora-dir`, LoKr | nothing |
| LoRA profiles and stacks (`lora.conf`, `krea2-{profile}` IDs) | gateway expands a profile into `loras` | gateway (exists today as config and routing code) |
| Fast LoRA paths (`lora-fast`: int8 LoKr halves the default stack's denoise, 19.76 -> 10.17 s; the MXFP4 pair for krea2) | radium kernel library, if upstream's generic path measures slower | plugin. Upstream's LoKr speed and exactness with wide factors: **unverified** |
| MXFP4 image models (krea2, kroma, kroma-031, qwen-image) | upstream's kernels; the model's plugin stops refusing the format | a patch of tens of lines to `rad_linear.h` and the two plugins, or a plugin copy. Size **unverified** until phase 0 |
| Layer offload to RAM, restore on demand | upstream's fleet: partial park, host copies, background host fill, flex KV given back first | nothing. One gap: a park discards that model's conversations (KV), so the next turn re-prefills (10.7-13.8 s at 32K tokens, against about 1 s restored). Patch P1 |
| MCP | gateway (`mcp/` crate, unchanged) | gateway |
| OpenAI image API | upstream's own routes | nothing |
| Custom APIs: keys file, `routes.toml` presets, LiteLLM, logs, Krea 2 Lab | gateway | gateway |
| Kernel gains over upstream | radium kernel library in front of libr4d; the core half of each offered upstream | plugin + patches P2 |
| Threads over processes | upstream's fleet as it is | nothing; `arbiter.rs`, `policy.rs`, `pool.rs`, `vram.rs`, `kvsave.rs`, the protocol and `core/mempress` retire |

## The layers

```
clients ──> radium-gateway (Rust, one process)        keys, presets, LoRA profiles, MCP, LiteLLM, logs, Lab
                │  public HTTP + /admin/fleet only
                v
            radiance (upstream release, one process)   every model, fleet, park to RAM
                │  loads from its home, in this order
                ├── kernels:        libradium, libr4d
                └── architectures:  upstream's, + radium's out-of-tree ones
```

**L0. Upstream, pinned to a release tag.** A checkout in its own build tree. Never edited by hand.

**L1. Patch series** (`patches/`, applied to L0 by script; a failed patch stops the build). Rule:
a patch exists only if a plugin or the gateway cannot do it, and each is tagged *upstream
candidate* or *carry*. Target: under 1k lines.

| | Patch | Est. lines | Files | Tag |
|---|---|---|---|---|
| P0 | MXFP4 allowed for generators: `linear_retired` skipped where a plugin opts in; krea2 and qwenimage21 opt in | tens (**unverified**) | `arch/common/rad_linear.h`, two plugins | carry (upstream retired the format on purpose) |
| P1 | KV survives a park | 150-400 | `engine.cpp`, `mem/prefix.*`, `mem/kvtier.*`, `sched/scheduler.*` | candidate (upstream lists it as not done) |
| P2 | Tree replay in the core for the fused tree GDN kernel | small (**unverified**) | `qwen35_fp8`, scheduler hook | candidate |
| P3 | Text behaviours production has on: loop guard, thinking wrap-up, strict tool grammar | 100-300 each | scheduler, `oai.cpp`, `config.cpp` | candidate each; drop any that upstream declines and that is not missed |

Not in the series, on purpose: anything for memory arbitration, the manager contract, the hot
cache, VRAM blocks, radiance.conf. Those are the patches the earlier studies priced as the
recurring pain (`fleet.cpp`, `engine_bringup.cpp`, the device layer).

**L2. Out-of-tree plugins** (`plugins/`, built with upstream's `rad_add_plugin`, installed into
its home; rebuilt at every release because the ABI number moves).

| Plugin | Contents | Kept while |
|---|---|---|
| `libradium` (kernel library, first in `server.kernels`) | fused tree GDN with path replay (50.7 us against upstream's 53.8; Swift 119.8 / 115.4 tok/s against 115.8 / 110.6 on the same file); int8 LoKr and the MXFP4 LoRA pair; Inkling tree ops; later the GGUF exact-code kernels | each row beats upstream's on the release's benchmark. A row that no longer wins is deleted |
| `esrgan` (architecture) | the three upscalers | upstream has none. Needs the upscale generator kind: small core patch, **unverified** |
| krea2 modes (identity edit, Kroma enhance) | radium's pipeline modes on upstream's krea2 | upstream's own edit path does not replace them. The largest single piece: it reaches into `core/gen` today |
| Inkling tree drafter | radium's DFlash2 tree on upstream's `inkling2` | it keeps its +5% at temperature 1 (+17% greedy) over upstream's best |

**L3. Gateway.** `radiance-manager` without its memory half: about 3.5k of 11.1k lines of Rust go
(`arbiter`, `policy`, `pool`, `vram`, `kvsave`, `protocol`), and `manager.rs` shrinks to
supervising one child. It reads `routes.toml`, the keys file and the LoRA profiles, and proxies.
It depends on nothing but upstream's documented HTTP surface, so an upstream release cannot break
its build.

**Configuration.** The engine reads upstream's `radiance.yaml`, written by hand, checked in. No
translation layer from `radiance.conf` (one would have to follow every upstream option). The
gateway keeps `routes.toml` and the LoRA profiles. `radiance.conf`, `radiance.defaults.conf` and
the convergence work on option names end.

## What is given up

Stated so that it is a decision and not a surprise:

- **Crash isolation and per-model restarts.** One fault or driver reset takes every model; an
  upgrade restarts all of them at once.
- **The hot cache** (conversations across a restart) and **manager-owned VRAM blocks** (Swift
  ready in 1.5 s against about 11 s). After an upgrade every conversation re-prefills once.
- **Elastic KV floor and image arena levels.** Upstream reserves one full-length context a model.
  Co-residency of Swift with an image model may end; then every image request parks part of Swift
  (which is the offload path working as designed, but slower than today's co-residency).
- **fp8 KV caches and `attn-prefill-fp8`** (+20% Swift prefill at 221K tokens): upstream's `i8`.
- **M2XFP4, and MXFP4 for text.** Glimmer and both Inkling entries are re-converted (IQ4R / IQ8R);
  Swift already serves IQ4R-L. `radiance-qwen-amd` (AMD's calibration, not reproducible) is
  retired or becomes a duplicate of Swift.
- **Remote text encoder and VAE on the Mac**, unless upstream's on-card encoders do not fit; then
  it returns as a patch.
- Layout cache, staged resolution, critic lane, admission wait room (429 past the queue), DSpark.

## Models

| Served today | Container today | On the new stack |
|---|---|---|
| radiance-swift (+ Pi LoRA) | IQ4R-L | as is; upstream's `qwen35_fp8`, tree kernel from `libradium` |
| radiance-qwen-amd | MXFP4 (Quark) | retire (owner's call) |
| radiance-glimmer | M2XFP4 | re-convert for `museglimmer_ct` (IQ4R-V4 or w5a8); speed unmeasured |
| inkling-2-mini, -nofilter | M2XFP4 experts | upstream's IQ4R-V4 container on `inkling2`; nofilter as a runtime LoRA if `inkling2` binds one (**unverified**), else a merged copy |
| krea2, kroma, kroma-031, qwen-image | MXFP4 | **unchanged files**, P0 |
| krea2-hq, moss | IQ8R-256 | as is |
| esrgan-4x, realesrgan-x4plus, ultrasharp-4x | bf16 | `esrgan` plugin |

## Phases

Each phase ends at a gate; production (`build/`, the running manager) is untouched until phase 3,
because the new stack lives in its own tree and port.

**Phase 0. Spike, about a week, production stopped only for the timed runs.** A hand-started
upstream 2.4.1 process. Measure, in this order (the first failure that cannot be fixed cheaply ends
the plan as written):

1. krea2's MXFP4 file on upstream with P0: does it load, what does P0 cost in lines, do the
   pictures match radium's.
2. The default LoRA stack through `loras`: exact LoKr with the wide factors, denoise time against
   radium's 9.38 s.
3. Swift IQ4R-L with the 16-row drafter and the Pi adapter: tok/s at temperature 1.
4. Swift and krea2 in one fleet, alternating: park and restore times, VRAM with upstream's
   on-card encoders and the full-context KV floor, what a parked conversation costs.

**Gate 1**: MXFP4 images and LoRA work with a series under about 300 lines; alternation is no
slower than today by more than the owner accepts.

**Phase 1. Gateway.** A proxy mode in the manager behind a flag, tested against the spike process:
profiles to `loras`, presets, MCP, LiteLLM, keys.

**Phase 2. Carry.** P1; `libradium` with the tree kernel and the LoRA fast paths; the esrgan
plugin; re-convert Glimmer and Inkling; krea2 modes. Offer P1, P2 and the GPU GPTQ factor upstream.

**Gate 2**: every served model qualified on the new stack on a spare port: tok/s, pictures,
usecase-bench, a soak. Anything not ready stays listed as lost at cut-over, with the owner's
consent.

**Phase 3. Cut-over.** The unit starts the gateway and one engine. Rollback is the old unit: the
old tree and `build/` stay in place until a release has been synced once. AGENTS.md is rewritten
(it describes one manager, one process a model, `radiance.conf`); the old engine stays on a branch.

**Phase 4. Steady state.** At each upstream release wanted: `scripts/sync-upstream TAG` checks out
the tag, applies the series, builds engine and plugins, runs the tests and the benchmark gate, and
reports. Expected cost when the series applies: hours. When a patch fails: the size of that patch.
Each accepted upstream contribution deletes a patch.

## Effort

From the earlier studies' work packages, with the arbiter, broker and hot-cache work removed and
the image work reduced by the three facts above: about **20-30 agent-days** to cut-over, of which
the krea2 modes and the re-qualification of every model are the larger half. This is an estimate
from reading; phase 0 replaces it with a measured one.

## Decisions wanted from the owner

1. Accept what is given up above, in particular crash isolation and the hot cache?
2. `radiance-qwen-amd`: retire?
3. Configuration: adopt `radiance.yaml` outright (recommended), or keep `radiance.conf` and
   generate the YAML?
4. Run phase 0 now? It needs production stopped for the timed runs.
5. Which of P3's text behaviours must survive if upstream declines them?
