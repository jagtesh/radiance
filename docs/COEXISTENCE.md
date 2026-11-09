# LLM and image residency

The live GPU validation below was performed with the original Radiance 1.3
engine. The 1.12 + M2XFP4/local update retains the configured matrix and headroom,
but its GPU coexistence is not yet validated. See [the engine update](RADIANCE-ENGINE-UPDATE.md).

## 2026-11-01 Krea edit update

User requested Krea edit concurrency after MXFP4 diffusion and Mac auxiliary migration. `krea2-edit` is now an alternative image worker alongside either LLM; in the image-only set it is an alternative to `kreation`. This prevents duplicate Krea workers in that set. CPU transitions passed against the actual router. A supported SIGHUP applied the policy and Swift was loaded afterward. A real default-target 840x1256, ten-step Krea edit then passed with Swift resident and healthy, using Mac MLX Q4 conditioning and MPS FP16 VAE. This is a bounded coexistence check, not full-context simultaneous prefill qualification. Anygles remains exclusive and unqualified; its local encoder/SAM path is not migrated. The older engine/context/quantization measurements below are historical.

## Shared GPU budget (2026-11-02)

Concurrent PyTorch image profiles cap the caching allocator at 9 GiB using
`worker.max_torch_vram_gib`. ComfyUI's free-memory estimate now also respects
that allocator limit, so its existing offload policy can act before allocator
OOM. This cap excludes driver/context memory and non-PyTorch allocations.

Shared single-GPU Radiance profiles use `shared_gpu_memory` with the explicit
AMD sysfs device. The launcher subtracts private resident VRAM of live DRM clients from the configured
image reservation, keeping at least 128 MiB of new headroom. Device-wide used memory is not
credited: it can include retired allocations awaiting driver cleanup. Radiance still
measures actual device usage itself. Thus resident image memory is counted once,
and the remainder stays reserved for image growth. The native engine and routing
matrix are unchanged. Missing/invalid device accounting fails the launch.

Budget arithmetic, allocator-aware free memory, profile validation and actual
router matrix regressions pass. Live Swift/Krea-edit checks passed in both orders with 150000 context; the same
Krea worker stayed resident when Swift joined it and completed a warm
840x1256/10-step edit in 24.15s. Swift-first Krea completed in 50.72s including
a new load. Swift was left ready, Krea unloaded. A small actual ROCm allocator
probe also rejected an over-cap allocation. Other capped image profiles have
not all been GPU-tested again. Receipts: `/code/ComfyUI/experiments/mac_mlx/results/shared-budget-*.json`.
Routing permission does not guarantee arbitrary request peaks or sufficient host RAM.

## Active policy

llama-swap's matrix router allows Swift Radiance plus one light image
backend, or multiple light image backends without Radiance. Heavy image/video
workflows remain exclusive. Each inference service retains its own queue; no new gateway
or shared scheduler is introduced. Manual model load/unload remains available in
the llama-swap app and at `POST /api/models/unload/<model-id>`.

Light backends: Qwen Image 2.1 Q4 (generation or editing), Kreation/Krea2 Q4,
Moss SFT INT8, and Z-Image Turbo INT8. Qwen generation/editing are alternatives
because separate service processes duplicate the same weights. Z-Image has a Python model engine/workflow and a `z-image` catalog entry.

Progress:

- [x] Inspect installed model weights and upstream v266 matrix semantics.
- [x] Add Z-Image Python engine/workflow using installed weights and libraries.
- [x] Configure allowed combinations in YAML; test real router behavior with fake workers.
- [x] Apply while idle and run a representative GPU coexistence check.
- [x] Record measured limits, manual controls and final configuration.

Radiance retains full 262144 context configuration. Its attention/KV allocation
plus weights consumes most of the 32 GiB GPU; media backends may offload weights
to host memory and run slower. An allowed combination is a residency policy, not
a guarantee that arbitrary simultaneous resolutions/prompts fit. Host/GPU memory,
request order and active inference peaks still matter. No LTX Mac migration or
optional prompt-expansion GPU retest is included here.

Z-Image default validation passed: 1024 square, 8 steps, 36.517 seconds,
using the installed INT8 ConvRot transformer, CPU Qwen3 text encoder, and AE VAE.
All 33 CPU inference tests pass, including the real-router matrix eviction and
manual unload test. GPU metrics are live via the already installed
`/opt/rocm/core-10.0/bin/rocm-smi`, discovered through the unit PATH. YAML
`performance.disabled: false` and `performance.every: 5s` control polling. The idle
router was restarted to enable discovery; no backend/KV was resident. Monitoring
evidence: `build/pytorch-validation/gpu-monitor.json`.

## Allowed sets and manual controls

The source of truth is `routing.router.settings.matrix` in
`deploy/llama-swap/config.yaml`:

| Residency | Allowed combination |
| --- | --- |
| LLM plus image | Radiance + one of `qwen-image`, `qwen-edit`, `kreation`, `krea2-edit`, `moss`, `z-image` |
| Images without LLM | Any subset of `moss`, `z-image`, plus either `kreation` or `krea2-edit`, plus either `qwen-image` or `qwen-edit` |
| Glimmer alternative | `radiance-glimmer` alone; neither Swift nor image backends coexist with it |
| Other workflows | One backend alone; all other backends are evicted |

Only requested models start. Radiance has eviction cost 100, so requesting a
second light image while Radiance is loaded replaces the previous image backend
rather than evicting the LLM. To keep two image backends instead, use Radiance's
Unload control in the llama-swap app (`http://192.168.2.191:8000/ui/`), then load
or request the image backends. API equivalent:
`POST /api/models/unload/radiance-swift` with the configured Bearer API key.
Manual unload loses that process's KV cache. A later LLM request loads Radiance
again and retains only one of the light image backends. This is residency
control, not an administrative block on new LLM requests.

## Limited live validation

The matrix was applied by SIGHUP to the idle router, preserving PID 2068841.
Radiance then served a real LLM request; Qwen Image 2.1 completed its default
1024x1024, 25-step image in 49.290 seconds with Radiance resident. A separate
512x512 one-step wiring check passed in 12.789 seconds. Radiance PID 2076399
remained unchanged; its configured context and attention KV capacity remained
262144 tokens (8 GiB attention cache, plus hybrid/draft state). Both services were
left ready. Sampled combined VRAM usage reached approximately the card's capacity;
PyTorch can retain allocator reservations, so this is not purely active tensors.
There is little spare VRAM for larger simultaneous work.

The operator requested limited testing, so the broader multi-model smoke runner
was stopped after the Qwen result; its next Kreation request was cancelled.
Kreation readiness and routing eviction were observed, but this is not a completed
Kreation coexistence generation. Moss/Z-Image coexistence and the full image-only
set were not GPU-tested. All policy transitions (including manual unload and
image-only co-residency) passed CPU tests against the actual pinned router.

Evidence: `build/pytorch-validation/coexist-radiance/results.json`,
`coexist-qwen-quick/results.json`, and `coexist-final.json`. This preserves cache
residency across the tested image switch; it does not validate persistent KV
restoration or a full-window prefill. The Radiance memory/context profile was not
changed for this policy.

## Code ownership

Our engines and workflows are tracked under `inference_service/models/` and
`inference_service/workflows/` in this repository. They still reuse the installed
ComfyUI inference libraries, custom model loaders and kernels. Removing that
external dependency is deferred; no new inference implementation was placed in
ComfyUI's tree during this change.

### Corrected live-client accounting

The initial device-wide accounting let a Swift-first reload start with 128 MiB
headroom and grow attention KV to about 300k tokens. Earlier load-order success
proved requests completed, but did not verify the intended KV allocation. This
was a correctness gap in the first validation and caused severe Krea offloading.
The corrected launcher deduplicates live DRM client IDs, counts private resident
VRAM on the configured PCI device, and ignores retired allocations. Tests cover
dead allocations, shared buffers, duplicate fds, other devices and unitless zero
counters. Fresh Swift-first validation restores 9776 MiB headroom and 158352
attention KV tokens at a 150000 serving limit. Krea retains about 5.1 GB of weights
and the warm 840x1256/10-step request takes 24.58s (about 20.3s sampling), compared
with 36–37s sampling under the erroneous allocation. Mac conditioning remains
MLX Q4 GPU (~0.93s) and VAE remains MPS FP16 (~1.36s decode).

The corrected Krea-first warm request also passed in 25.36s, with 153648
attention KV tokens. Both workers are left ready.
