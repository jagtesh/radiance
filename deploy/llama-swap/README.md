# Unified local inference

Downloaded DFlash models default to **neural DF16**. See [model coverage](../../docs/DFLASH_DEFAULTS.md)
and [Swift mode switching](../../docs/SWIFT_DECODE_MODES.md)
for the persistent selector, matched bundle and next-load behavior.

llama-swap remains the public router on port **8000**. Radiance serves LLM
requests; thin Python workflow services serve images, edits, camera transforms,
upscaling and audio/video. Each service owns its own bounded queue. There is no
additional gateway, GPU mode controller or shared request queue.

## Architecture and ownership

```text
Clients -> llama-swap (routing, aliases, readiness, process residency)
           |-- LLM -> Radiance server
           |           `-- native queue/scheduler, generation and KV cache
           `-- Image/video -> Python workflow service
                              `-- bounded queue/deadlines -> private worker
                                  -> Python workflow -> model engine
                                      -> shared libraries/kernels
                                      -> local or remote Mac encoders
```

Radiance is a direct sibling of the media workflow services. Its config launcher
executes the native server; LLM requests do not pass through the workflow service.

| Component | Owns |
| --- | --- |
| llama-swap | Model selection/aliases, proxy admission limits, readiness, backend startup/shutdown and residency policy |
| Radiance server | Native LLM admission queue and scheduler, generation/cancellation, context allocation and in-memory KV cache |
| Image/video workflow service | Per-service bounded inference queue, request deadlines/cancellation, private PyTorch worker lifecycle and media responses |
| Python workflow and model engine | Explicit workflow sequence and reusable model inference operations, respectively |
| Local/remote encoder | Text or image-conditioned encoding requested by the media workflow; no ownership of Radiance's queue or KV cache |

The router's proxy concurrency limit is separate from each backend's inference
queue. KV state belongs to the resident Radiance process: unloading/stopping that
process loses it. The current matrix policy keeps Radiance alongside one selected light image
backend; heavy workflows or manual unload can evict it. Router reload can retire
backends. Keeping llama-swap running does
not preserve a stopped backend's KV cache. Persistent KV restoration remains unvalidated; representative Radiance/Qwen
coexistence passed. See [allowed combinations](../../docs/ROUTING-AND-CONFIG.md#residency-and-admission).

## Model catalog

The live router lists all 20 models after the authorized 2026-10-25 reload.
The router PID stayed 2068841; resident backends were retired and their KV lost.
No backend is preloaded. No Heretic entry exists here.

| Canonical ID | Compatibility aliases | Inference workflow |
| --- | --- | --- |
| radiance-glimmer | glimmer, muse-glimmer-30b, glimmer-dflash2 | Muse Glimmer 30B adaptive M2XFP4/DFlash2; text/tools/reasoning, standalone |
| radiance-swift | swift-abliterated | Swift MXFP4/DFlash2, full 262144-token context |
| kreation | krea2, comfy-krea2 | Krea Turbo Q4, three LoRAs, Mac text encoder |
| kreation-full | — | Original FP8 Kreation, local text encoder |
| qwen-image | comfy-qwen-image | Qwen Image 2.1 Q4 generation |
| qwen-edit | comfy-qwen-edit | Qwen Image 2.1 Q4 editing |
| flux2 | flux2-klein-4b, comfy-flux2 | Flux2 Klein Q4 |
| kroma-031 | comfy-kroma | Kroma 0.3.1 Q4 |
| kroma | — | Kroma 0.3 with CPU text encoder |
| kroma-enhance | — | Kroma source-image enhancement |
| moss | moss-image-sft, comfy-moss | MOSS SFT INT8 and skip-layer guidance |
| z-image | z-image-turbo, zimage | Z-Image Turbo INT8, CPU text encoder |
| krea2-edit | — | Grounded identity edit and reference-model patch |
| krea2-anygles | — | Native MoGe/SAM camera control |
| krea2-anygles-loras | — | Camera control with the alternate adapter stack |
| firered-edit | — | FireRed 1.1 Lightning editing |
| esrgan-upscale | — | Alpha-preserving 4x ESRGAN |
| spaceship | — | Plain Krea generation, optional styling/prompt expansion |
| ltx-text-video | — | LTX 2.5 two-stage text-to-audio/video |
| ltx-image-video | — | LTX 2.5 two-stage image-to-audio/video |

All six previous image-service IDs remain aliases. Aliases share their canonical
service process. `GET /v1/models` lists all 20 IDs. Three preserved
profiles are disabled because their original weights were deleted:
`chroma-hd`, `qwen-image-local`, `qwen-edit-local`. They refuse direct launch and
are absent from the router catalog. Current Qwen 2.1 uses the installed
`qwen-image-2.1-UC-Q4_0.gguf`; both Q4 workflows remain enabled.

The matrix policy allows Radiance plus one of Qwen Image (generation or editing),
Kreation, Krea Edit, Moss SFT, or Z-Image. Without Radiance, those light image backends can
coexist; Qwen generation/editing remain alternatives. All other workflows run
alone. See [the residency and admission rules](../../docs/ROUTING-AND-CONFIG.md#residency-and-admission).
Idle unloading and automatic config watching remain disabled. Each service still
owns its inference queue; coexistence does not add a shared inference scheduler.

## Boundaries and settings

Runtime/profile selection is config-driven. Inspect the active generated profiles
and loaded bundle identity; older 1.3/1.12 deployments are historical. Use matched
engine/architecture/kernel bundles. [Current configuration sources](../../docs/ROUTING-AND-CONFIG.md)
and [decode selection](../../docs/SWIFT_DECODE_MODES.md) are the operating guides.

- `config.yaml`: public model IDs, aliases, readiness paths, GPU grouping and API keys.
- `profiles/radiance-swift.json` and `profiles/radiance-glimmer.json`: native weights, context/headroom, queue bound,
  response choices, batching and reasoning settings.
- `profiles/pytorch-*.json`: workflow module, interpreter/library paths, optional
  dependency paths, queue bounds and process/request deadlines. No JSON recipes.
- `inference_service/workflows/*.py`: workflow logic ABOVE the model layer;
  explicit adapter sequence, conditioning, sampling and decoding choices.
- `inference_service/models/*.py`: reusable model-specific engines and operations.
  Shared modules also supply tensor transport, kernels/loaders and API/process logic.
- `llama-swap.service`: supervises the router and all descendants. Competing legacy
  standalone inference units remain disabled and conflict with it.

Each Python service owns a private persistent PyTorch worker over pipes. It calls
installed inference libraries directly; it does not start ComfyUI's server,
WebUI, graph executor, queue or history store. Model selection is fixed by the
Python workflow. Clients cannot load arbitrary checkpoints or submit graphs.

Profiles and Python modules take effect on the next ordinary service load.
An already resident worker keeps its loaded code/settings until unloaded. The
standalone `deploy/swift-abliterated.conf` is not read by the Radiance profile;
change context/headroom in `profiles/radiance-swift.json`.

Radiance concurrency/unfinished-request limits come from the active text profile
and current `/server_info`; shared modes target twelve concurrent requests,
subject to KV reservations. Python services normally allow one active job plus
four parsed waiting jobs, with overflow waiting before parsing. Production queue
wait time is unlimited (`wait_timeout: 0`); body/execution deadlines remain
separate profile settings. Native/router capacity waits by default; explicit
rejection modes and impossible/invalid requests can still return errors. See the
[waiting contract](../../docs/API_REFERENCES_AND_WAITING.md).

Active disconnect, execution timeout or inference/protocol failure stops the
private worker before releasing admission, then fails service readiness. A queued
disconnect never submits work. There is no silent worker restart or generation
retry. Recover with `POST /api/models/unload/<canonical-id>` and request the model
again. Unloading discards loaded tensors and backend caches. The router unit uses
`OOMPolicy=continue`; private workers default to `worker.oom_score_adj: 500`,
so a worker OOM can fail that service without stopping the router.

LTX explicitly separates text-encoder and diffusion residency to fit this host.
Its 15 GiB Gemma and 21 GiB transformer are loaded in phases, with encoder weights
released after conditioning and diffusion weights released before VAE decoding.
Optional prompt-generator weights are released before the main text encoder loads. Repeated video requests reload these phases; they
do not keep both large model families resident. Precision/sampling stay unchanged.

## API

Use `http://192.168.2.191:8000/v1` from LAN clients or
`http://127.0.0.1:8000/v1` locally, with a configured API key. Existing credentials
are retained in `config.yaml`.

Chat uses `/v1/chat/completions` with `radiance-swift` (or its alias), including
streaming. Image generation uses `/v1/images/generations` with JSON `model`,
`prompt`, optional `seed`, `size`, `steps`, and `response_format: b64_json`.
Only `n=1` is supported. Quality accepts `auto`/`standard`; unknown fields are
rejected. Defaults and meaningful overrides are defined by each Python workflow.

Multiple references and transient-capacity waiting are documented in
[API_REFERENCES_AND_WAITING.md](../../docs/API_REFERENCES_AND_WAITING.md), including
OpenAI-compatible `image[]` multipart uploads, JSON `images`, supported workflows,
configuration switches, cancellation behavior, and remaining resource constraints.

Edits/camera/upscale use `/v1/images/edits` with multipart `model`, `image` and
`prompt` (optional for camera/upscale). Image uploads accept PNG/JPEG/WebP.
Qwen and FireRed edits honor explicit `size` and use black bands to preserve reference aspect ratios; `auto` retains reference-derived sizing. Camera/upscale retain their workflow-specific sizing. Anygles accepts
`yaw`, `elevation`, `distance`. Spaceship JSON accepts booleans `darkbrush` and
`expand_prompt`. ESRGAN has fixed 4x scaling and no sampling-step override.
Multipart booleans, where applicable, are strings `true`/`false`.

Pinned llama-swap v266 lacks model dispatch for `/v1/videos`. Use its existing
passthrough: `/upstream/ltx-text-video/v1/videos` with JSON or
`/upstream/ltx-image-video/v1/videos` with multipart image. Include the canonical
workflow ID in `model`. LTX accepts integer `seconds` (1..10), fixed 24 fps,
`size` in multiples of 64 and optional `expand_prompt`. Defaults are 640x320/3s
for text and 320x640/10s for image. Fixed two-stage sigma schedules reject generic
step overrides. Video responses contain synchronous inline MP4 `b64_json`, media
type, dimensions, frame count and fps; this is a custom media extension, not the
asynchronous OpenAI Video Jobs API.

All responses represent completed inference, and inline media remains usable
after unloading. The thin MCP adapter now provides protocol compatibility on the original
`:4206/mcp` and `:4209/mcp` endpoints, with the existing MCP Basic credentials.
It calls these image/video APIs and owns no inference queue or model process.
See [MCP setup and compatibility](../../docs/MCP-ADAPTER.md).

`/running` observes residency without causing a load. `/ui/` and model log views
remain llama-swap features. `/upstream/<model>/...` can load/swap a stopped backend.
Public `/health` means router health; service `/health` is checked during loading.

`config.yaml` sets `logLevel: info` and `captureBuffer: 0` to keep operational
logs and activity metrics without retaining request/response bodies in Activity.
Backend output is separate; Radiance's default info level reports counts/timings
without prompt text. These settings became active at the authorized restart on
2026-10-26. Watching remains off, and SIGHUP can retire resident backends and
discard their KV cache.

## Setup and verification

Router builds now follow upstream `main`, resolved in `build.json`, with the
reviewed `radiance-discovery.patch`. The adapter reads loaded model facts from
Radiance's API and retains them in the configured SQLite discovery store. LLM
capabilities are no longer duplicated in YAML. See the
[metadata ownership contract](../../docs/ROUTING-AND-CONFIG.md#radiance-metadata-ownership-and-discovery)
for modalities, input/output budgets, cache lifetime and the current activation
status. Upstream `main` alone does not supply this Radiance adapter.

The authorized restart on 2026-10-26 activated `main+f803258+radiance`.
Health, version, 20-model catalog and SQLite store checks passed. Backends load
on demand; capability discovery refreshes as each model becomes ready.

```sh
python3 scripts/setup-llama-swap.py
# Resolve latest upstream main, build/test and install on disk without restarting:
python3 scripts/build-llama-swap.py --refresh --install
# Optional camera dependencies, isolated from installed ROCm/PyTorch:
python3 scripts/setup-pytorch.py --camera
build/llama-swap/llama-swap -config deploy/llama-swap/config.yaml -validate
build/llama-swap/venv/bin/python -m unittest discover -s tests/inference -v
```

`setup-llama-swap.py --refresh` also resolves the upstream branch. Without
`--refresh`, builds reproduce the last resolved source and reviewed patch.
`upstream.json` is the previous v266 release receipt for rollback. Installation
uses atomic replacement, leaving any running router's executable inode and
backend processes intact. New code requires a planned router start; it is not
applied by replacing the file or sending SIGHUP.

These setup/validation commands never start or restart inference services. The
base ROCm environment and inference libraries at `/code/ComfyUI` must already
exist; this deployment reuses that installed stack. `--check` on
`python -m inference_service --config <profile>` validates without launching.
Camera dependencies are commit/version pinned in
`inference_service/requirements-camera.lock` and installed under ignored
`build/pytorch-deps`. Existing encoder tunnels/render-device setup remain in use.
No model files or legacy containers/volumes are deleted.

The host cutover command `sudo bash scripts/deploy-llama-swap.sh` is disruptive.
It saves the unit inventory, stops/disables competing legacy inference units,
stops old image containers, installs the router unit and starts it. Do not use
that script merely to apply a profile edit.

For isolated GPU tests, arrange empty router residency first, then run
`/code/ComfyUI/.venv/bin/python scripts/smoke-pytorch.py <profile names>`.
It refuses concurrent router-owned inference, starts/stops test services
sequentially and retains logs/media/results under ignored `build/pytorch-validation`.
`--fast` checks one-step image wiring only; omit it for default workflow tests.
Full architecture, migration inventory and validation status are documented in
[Python workflows](../../docs/PYTORCH-WORKFLOWS.md).

## Changes and rollback

The Python catalog was activated with an explicitly approved SIGHUP while the
router was idle. PID 1937735 stayed unchanged. This reload did not restart the
router process. A later optional LTX check hit host OOM and systemd automatically
restarted the router once (now PID 2027919); OOM containment and encoder overlap
were then fixed without another restart. **v266 reload shuts down its old backend routers and can unload
models**, so it is not cache-preserving. Automatic config watching stays off.
Never unload Radiance expecting to retain its in-memory KV cache; persistent
hybrid KV restoration is still unvalidated. The current light-model coexistence
matrix has limited GPU validation; larger simultaneous workloads remain untested.

The previous seven-service Comfy catalog is `config.comfyui.yaml`; its `comfy-*`
profiles and workflow JSON remain rollback-only. To roll back only this migration,
arrange idle residency, restore that config to `config.yaml`, validate and send
SIGHUP to the existing router. Treat that as a deliberate cache-losing reload.

The original pre-llama-swap host/unit inventory remains under
`build/llama-swap/rollback/<timestamp>/`. Returning to that older ownership model
requires stopping/disabling llama-swap, restoring recorded unit settings and
starting only the intended legacy engine/containers. Do not run both lifecycle
owners together. That host rollback does not restore a discarded LLM cache.

LTX memory compatibility is selected by `worker.comfy_memory_management: true`
in its two profiles. This restores ComfyUI allocator/Aimdo/DynamicVRAM startup,
which direct node imports alone omit. Other profiles default to their existing
legacy memory behavior. See the configuration audit in
[the workflow record](../../docs/PYTORCH-WORKFLOWS.md) for evidence and the pending
GPU confirmation of this correction.

## GPU monitoring

Open the Performance tab in the llama-swap app for GPU utilization, VRAM,
temperature, fan and power. The existing ROCm `rocm-smi` executable is exposed by
the unit PATH; no monitoring daemon was added. Config polling with
`performance.disabled` and `performance.every` in `config.yaml` (currently false
and 5s). `/api/performance` returns JSON and `/metrics` exposes Prometheus metrics;
use the configured API key. GPU readings were verified against the R9700. These
are whole-device metrics, not per-workflow or KV-cache attribution.

## Glimmer alternative

Select `radiance-glimmer` or alias `glimmer`. llama-swap loads it on demand and
unloads incompatible resident services automatically. `ttl: 0` keeps it resident
until another model needs the GPU or it is manually unloaded. Radiance owns
its queue and KV cache; process eviction discards that cache.

The JSON profile selects the pinned Glimmer engine and our 19.98 GiB archive:
Unsloth UD-Q5 input, adaptive M2XFP4 linears, wider sensitive weights and matching
Glimmer DFlash2. It uses TP1/C1, full 131072-token training context, FP8 KV, five
unfinished requests and 4096 MiB headroom. Text, reasoning, streaming/required
tools, tool results, JSON schema and prefix reuse passed GPU checks. It advertises
text input only; the staged vision checkpoint is not integrated. C1 reports
`supports_parallel_tool_calls: false`.

Glimmer stays outside shared matrix sets, so `+auto:orphans` gives it standalone
residency. Swift retains its existing engine/profile and shared-image policy.
The deleted Qwen alternative is absent from the catalog and its old profile is
disabled. The Glimmer cutover preserved router PID and credentials. See
[the runbook](../../TASKS.md) and
[validation receipt](../../docs/glimmer-validation.json).

## Reload configuration without restarting

After atomically updating `build/llama-swap/active.yaml`, run
`systemctl reload llama-swap`. This sends SIGHUP; check the service journal for
`configuration reloaded`. File watching stays disabled so a multi-file edit does
not trigger an intermediate publication.

The router validates the candidate first, then gives existing HTTP requests up to
10 seconds to finish. During the handoff new admissions receive 503 with
`Retry-After: 1`. If inference, a websocket, startup preload or scheduler swap is
still active, reload is deferred and the old configuration remains live; retry
when idle. UI event/log streams reconnect after successful publication.

Processes with identical complete effective model configuration retain their
PID, TTL and lifetime. Changed or removed workers retire after the drain; new
commands start on demand. Routes, aliases and authentication publish together.
Invalid configuration leaves the previous generation intact. Reload does not
run startup preloads. Changes inside a referenced launcher profile or executable
are consumed on its next launch; explicitly unload an existing worker if needed.

The production reload receipt and CPU-only worker-preservation checks are in
[`results/router-reload-20261111`](../../results/router-reload-20261111/production.json).
