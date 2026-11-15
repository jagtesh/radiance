# Unified local inference

Downloaded DFlash models default to **neural DF16**. See [model coverage](../../docs/DFLASH_DEFAULTS.md)
and [Swift mode switching](../../docs/SWIFT_DECODE_MODES.md)
for the persistent selector, matched bundle and next-load behavior.

llama-swap remains the public router on port **8000** and starts
`build/bin/radiance` directly for every model, text and image. There is no Python
launcher, gateway or shared request queue between the router and the engine; each
engine process owns its bounded queue and takes its own GPU lease.

## Architecture and ownership

```text
Clients -> llama-swap (routing, aliases, readiness, process residency)
           |-- LLM -> radiance (text model)
           |           `-- native queue/scheduler, generation and KV cache
           `-- Image -> radiance (image model)
                         `-- native queue, sampling, media responses
                             -> remote Mac encoders/VAE over HTTP
```

Every model's `cmd` is a `build/bin/radiance` command line generated from its
profile in `profiles/`, with `RADIANCE_HOME` supplied through the model's `env`.

| Component | Owns |
| --- | --- |
| llama-swap | Model selection/aliases, proxy admission limits, readiness, backend startup/shutdown and residency policy |
| Radiance server | Native LLM admission queue and scheduler, generation/cancellation, context allocation and in-memory KV cache |
| Native image engine | C++ model execution, image bounds, sampling, cancellation and media responses |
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

| Model ID | Inference workflow |
| --- | --- |
| radiance-glimmer | Muse Glimmer 30B adaptive M2XFP4/DFlash2; text/tools/reasoning, standalone |
| radiance-swift | Swift MXFP4/DFlash2, full 262144-token context |
| krea2 | Krea Turbo Q4, three LoRAs, Mac text encoder |
| krea2-skye | The same Krea Turbo worker as `krea2`, with the `skye` LoRA profile as its default (trigger word `rlyskye`) |
| qwen-image | Qwen Image 2.1 Q4 generation |
| qwen-edit | Qwen Image 2.1 Q4 editing |
| kroma-031 | Kroma 0.3.1 Q4 text-to-image |
| kroma | Kroma 0.3 text-to-image, with CPU text encoder |
| kroma-enhance | Kroma 0.3 image-to-image refinement: redraws a source picture's fine detail at the same size (see below) |
| krea2-edit | Grounded identity edit and reference-model patch. Runs alone (evicts the LLM). LoRA profile `edit` is the identity adapter only |

The router lists only models that run: the ten disabled entries (Flux2, MOSS, Z-Image, the Anygles
pair, FireRed, ESRGAN, Spaceship and the two LTX video workflows) were removed on 2026-11-14, with
their profiles and their MCP workflows. The router has no aliases: each model answers to its ID
only (removed 2026-11-13), and the MCP adapter uses the same names. The
fixed-sampling Swift IDs (`radiance-swift-ftp`, `-ftp-nothink`) are parameter sets, not aliases, and remain.

All six previous image-service IDs remain aliases. Aliases share their canonical
service process. Qwen Image/Edit, Kreation, Krea Edit and Kroma use native C++
release profiles. Mac conditioning and VAE remain HTTP auxiliaries. Retired
PyTorch serving profiles and local-Qwen aliases have been removed; unsupported
native workflows retain explicit disabled API routes.

The matrix policy keeps one model in memory at a time: every model is an exclusive
workflow, so loading one evicts whatever was resident, text or image. See
[the residency and admission rules](../../docs/ROUTING-AND-CONFIG.md#residency-and-admission).

### What `krea2-edit` takes

`krea2-edit` is the Krea 2 identity edit (the ComfyUI `Krea2-Identity-Edit` workflow). Send it
to `/v1/images/edits` with an instruction and:

- **one image**: that picture is edited ("change her outfit to a red raincoat");
- **two images, in this order**: the scene first, then the person or object to place in it
  ("place this person at the cafe table"). The model reads `[text | scene | person | target]`,
  and the fidelity boost (`ref_boost` 4) applies to the second image only; the scene's is 1.

The output size is 848 x 1264 unless `size` is given; a two-image edit at 1024 x 1024 takes about
65 s warm, a one-image edit about 33 s.

### Transparent pictures in an edit

- **One picture with transparency** is edited as a transparent picture: the result keeps an alpha
  channel (`background: auto`).
- **Two pictures** are references for one scene. A cut-out among them (a person on a transparent
  background) is a subject to place: the result is opaque, and the cut-out is flattened on white
  before the model sees it. Until 2026-11-14 any transparent input turned the whole request into
  a "transparent background" one, which returned the cut-out alone and ignored the other picture.
  Pass `background=transparent` to ask for a transparent result explicitly.

### What `kroma-enhance` does

`kroma-enhance` is image-to-image refinement, not text-to-image and not an upscaler.
A request to `/v1/images/edits` sends one source picture and a prompt. The pipeline
encodes the picture, adds about 25% noise (KSampler Euler/simple at denoise 0.25) and
runs 12 Kroma 0.3 steps guided by the prompt, then decodes at the source's own size.
The composition stays; fine detail and texture are redrawn. `size` is not accepted,
because the output always matches the source, which may be up to 1536 x 1536. It is
the same weights file as `kroma` (`kroma-enhance.rad`); `kroma` runs it with
enhancement switched off.

### Krea LoRA profiles and delta weights

The Krea workers run with `--lora-delta on`: a request's LoRA stack becomes one 4-bit delta
weight per layer, built on the card in about ten seconds the first time a loaded model uses
that combination of adapters and multipliers. Profiles live in `lora-profiles/krea2.json`. To change one:

```sh
scripts/lora-profile.py list
scripts/lora-profile.py set skye realism_engine=1.0     # edits the file, restarts the Krea
                                                        # workers and renders one test image
scripts/lora-profile.py build                           # restart and test every profile
```

Times with and without delta weights are in [docs/IMAGE_TIMINGS.md](../../docs/IMAGE_TIMINGS.md).

### Image size ceilings

Each image worker sizes its working memory at startup for the largest picture it will
accept (`--image-gen-max-pixels`) and refuses larger requests. Since every model now
runs alone, the generators are set to their architecture's own maximum, 4194304 pixels
(2048 x 2048); `kroma-enhance` takes the 1536 x 1536 its pipeline allows.

Idle unloading and automatic config watching remain disabled. Each service still
owns its inference queue; coexistence does not add a shared inference scheduler.

## Boundaries and settings

Runtime/profile selection is config-driven. Inspect the active generated profiles
and loaded bundle identity; older 1.3/1.12 deployments are historical. Use matched
engine/architecture/kernel bundles. [Current configuration sources](../../docs/ROUTING-AND-CONFIG.md)
and [decode selection](../../docs/SWIFT_DECODE_MODES.md) are the operating guides.

- `config.yaml`: public model IDs, aliases, readiness paths, GPU grouping and API keys.
  Its `cmd`/`env` values are generated: after editing a profile run
  `python3 scripts/radiance_profiles.py sync` (`sync --check` verifies).
- `model-profiles.json`: which profile each model ID launches in `config.yaml`.
- `gpu-policy.json`: lease policy the engine reads through `--gpu-policy`.
- `profiles/radiance-swift.json` and `profiles/radiance-glimmer.json`: native weights, context/headroom, queue bound,
  response choices, batching and reasoning settings.
- `profiles/native-*.json`: native C++ commands, model bounds and auxiliary configuration.
- `llama-swap.service`: supervises the router and all descendants. Competing legacy
  standalone inference units remain disabled and conflict with it.

Native model selection, sampling and request bounds live in the release profile
and C++ backend. Mac text/vision encoding and VAE are HTTP auxiliaries.
The Python launcher package, its ComfyUI compatibility services and the Python
inference workers were retired; GPU lease admission is part of the engine.

Profile keys become engine flags when the command is generated
(`scripts/radiance_profiles.py`): `dynamic_gpu_policy` -> `--gpu-policy PATH`;
`peak_vram_mib` on a `radiance-image` profile with a policy -> `--gpu-peak-mib N`;
`image_first_virtual_kv: true` -> `--image-first-virtual-kv`; `shared_gpu_memory`
-> `--shared-gpu-device PATH --shared-gpu-min-headroom-mib N`. `{root}` is the
repository root and `{port}` becomes llama-swap's `${PORT}`.

Native concurrency and KV limits come from the active profile and `/server_info`.
Router `/capacity` reports LLM slots; memory admission can still refuse a request.
A profile edit reaches a worker only through a regenerated command: render the
configuration again, then use the reload procedure below. A changed `cmd` retires
that worker at reload; unchanged workers stay resident.

## API

Use `http://192.168.2.191:8000/v1` from LAN clients or
`http://127.0.0.1:8000/v1` locally, with a configured API key. Existing credentials
are retained in `config.yaml`.

Chat uses `/v1/chat/completions` with `radiance-swift` (or its alias), including
streaming. Image generation uses `/v1/images/generations` with JSON `model`,
`prompt`, optional `seed`, `size`, `steps`, and `response_format: b64_json`.
Only `n=1` is supported. Quality accepts `auto`/`standard`; unknown fields are
rejected. Defaults and meaningful overrides are defined by each native model backend.

### Fixed-sampling Swift IDs

Two more IDs reach the same resident `radiance-swift` process with the sampling the
[Qwen3.8-27B model card](https://huggingface.co/Qwen/Qwen3.8-27B) recommends. The router
forces the values (`filters.setParamsByID` in `config.yaml`): whatever a request sends for
them is replaced, so a client cannot change them on these IDs. `radiance-swift` itself is
unchanged and still takes the client's values.

| ID | Thinking | temperature | top_p | top_k | min_p | presence_penalty | repetition_penalty |
| --- | --- | --- | --- | --- | --- | --- | --- |
| radiance-swift-ftp | the client's `reasoning_effort` | 1.0 | 0.95 | 20 | 0 | 0 | 1.0 |
| radiance-swift-ftp-nothink | forced off | 0.7 | 0.8 | 20 | 0 | 1.5 | 1.0 |

- The router rewrites the request body and cannot see whether a request turned thinking off,
  which is why the card's two sets are two IDs. A request that turns thinking off on
  `radiance-swift-ftp` still gets the thinking set; use `-ftp-nothink` for that.
- `-ftp-nothink` pins every spelling the engine reads for thinking: `reasoning_effort`,
  `enable_thinking`, `chat_template_kwargs` (replaced whole, so a client's other template
  variables are dropped), Anthropic's `thinking` and the Responses API's `reasoning`.
- Both IDs also pin `repeat_penalty` (the second spelling of `repetition_penalty`) and
  `samplers`, at the engine's default order, because a `samplers` list that leaves a stage
  out turns that stage off.
- Not pinned: `seed`, `max_tokens`, and the stages the card does not mention
  (`frequency_penalty`, `typical_p`, DRY, XTC).
- Served on `/v1/chat/completions` and `/v1/responses`. `/v1/messages` answers 400 on these
  IDs, because that endpoint refuses several of the pinned fields by name.
- `scripts/inference-mode.py` keeps these IDs when it renders the live config and drops only
  the critic ID.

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
runtime/llama-swap/llama-swap -config deploy/llama-swap/config.yaml -validate
python3 scripts/radiance_profiles.py sync --check
python3 -m unittest discover -s tests/inference -t tests/inference -v
```

`setup-llama-swap.py --refresh` also resolves the upstream branch. Without
`--refresh`, builds reproduce the last resolved source and reviewed patch.
`upstream.json` is the previous v266 release receipt for rollback. Installation
uses atomic replacement, leaving any running router's executable inode and
backend processes intact. New code requires a planned router start; it is not
applied by replacing the file or sending SIGHUP.

These setup/validation commands never start or restart inference services. The
tests need only the system Python with PyYAML; the router setup no longer creates
a Python environment. `python3 scripts/radiance_profiles.py show <profile>`
validates a profile and prints its `cmd` and `env` without launching.
Existing encoder tunnels/render-device setup remain in use.
No model files or legacy containers/volumes are deleted.

The host cutover command `sudo bash scripts/deploy-llama-swap.sh` is disruptive.
It saves the unit inventory, stops/disables competing legacy inference units,
stops old image containers, installs the router unit and starts it. Do not use
that script merely to apply a profile edit.

## Changes and rollback

Current image routes use native C++ releases. Route/configuration changes use
`systemctl reload llama-swap`; unchanged worker processes remain resident. See
the reload procedure below. Keep release artifacts and rollback snapshots intact.

The ComfyUI rollback catalog (`config.comfyui.yaml`, `comfy-*` profiles and
workflow JSON) was removed with the Python launcher that served it; it is in git
history only.

The original pre-llama-swap host/unit inventory remains under
`runtime/llama-swap/rollback/<timestamp>/`. Returning to that older ownership model
requires stopping/disabling llama-swap, restoring recorded unit settings and
starting only the intended legacy engine/containers. Do not run both lifecycle
owners together. That host rollback does not restore a discarded LLM cache.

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

After atomically updating `runtime/llama-swap/active.yaml`, run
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
run startup preloads. A rebuilt executable is consumed on a worker's next launch;
explicitly unload an existing worker if needed.

The production reload receipt and CPU-only worker-preservation checks are in
[`results/router-reload-20261111`](../../results/router-reload-20261111/production.json).

## Engine output and the router's drop-in

`logToStdout: proxy,upstream` (config.yaml) sends every engine's output to the journal as well as
the in-memory `/logs/stream/upstream` buffer: `journalctl -u llama-swap` keeps a failed start's
error. The unit's drop-ins live in `llama-swap.service.d/` here and `scripts/deploy-llama-swap.sh`
installs them (`30-vae.conf`: the Mac VAE origins the `/vae` proxy uses).

Boundary with the memory pressure manager (docs/MEMORY_PRESSURE.md): the router owns the public
endpoint, keys, the name-to-process map and starting a process on demand; it never evicts, applies
no TTL and does not limit concurrency for admission. Engines own admission and queueing; the
manager owns residency. The radiance-discovery patch is frozen: no new features; the plan is to
return to upstream llama-swap once co-residency (Stage 4) lands.
