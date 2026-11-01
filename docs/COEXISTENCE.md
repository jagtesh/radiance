# LLM and image residency

The live GPU validation below was performed with the original Radiance 1.3
engine. The 1.12 + M2XFP4/local update retains the configured matrix and headroom,
but its GPU coexistence is not yet validated. See [the engine update](RADIANCE-ENGINE-UPDATE.md).

## 2026-11-01 Krea edit update

User requested Krea edit concurrency after MXFP4 diffusion and Mac auxiliary migration. `krea2-edit` is now an alternative image worker alongside either LLM; in the image-only set it is an alternative to `kreation`. This prevents duplicate Krea workers in that set. CPU transitions passed against the actual router. A supported SIGHUP applied the policy and Swift was loaded afterward. A real default-target 840x1256, ten-step Krea edit then passed with Swift resident and healthy, using Mac MLX Q4 conditioning and MPS FP16 VAE. This is a bounded coexistence check, not full-context simultaneous prefill qualification. Anygles remains exclusive and unqualified; its local encoder/SAM path is not migrated. The older engine/context/quantization measurements below are historical.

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
