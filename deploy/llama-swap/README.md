# Unified local inference

> **Since 2026-11-15 17:24 UTC the router on :8000 is radiance manager, not llama-swap**
> ([deploy/manager/README.md](../manager/README.md), [docs/MANAGER.md](../../docs/MANAGER.md)).
> llama-swap stays installed and disabled as the rollback: `sudo deploy/manager/rollback-to-llama-swap.sh`.
> The rest of this file describes llama-swap as it ran until then, and still applies after a rollback.

Downloaded DFlash models default to **neural DF16**. See [model coverage](../../docs/DFLASH_DEFAULTS.md)
and [Swift mode switching](../../docs/SWIFT_DECODE_MODES.md)
for the persistent selector, matched bundle and next-load behavior.

llama-swap remains the public router on port **8000** and starts
`build/bin/radiance` directly for every model, text and image. Since 2026-11-15 it is
unpatched upstream llama-swap (v273), used as a thin proxy: routing, auth, starting and
restarting engines, logs. There is no Python launcher, gateway or shared request queue
between the router and the engine; each engine owns its bounded queue, and the engines
share the card through the memory manager (see [the boundary](#boundary-router-and-radiance)).

## Architecture and ownership

```text
Clients -> llama-swap (routing, auth, IDs, starting engines, logs)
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
| llama-swap | Model IDs, aliases and per-ID parameter sets, API keys, readiness, starting an engine on demand, logs |
| Radiance server | Native LLM admission queue and scheduler, generation/cancellation, context allocation and in-memory KV cache |
| Native image engine | C++ model execution, image bounds, sampling, cancellation and media responses |
| Local/remote encoder | Text or image-conditioned encoding requested by the media workflow; no ownership of Radiance's queue or KV cache |

The router's `concurrencyLimit` per model equals the engine's own bound, so it adds no queue
of its own. KV state belongs to the resident Radiance process: stopping that process (a manual
unload, a router restart or reload, or the memory manager's last resort) loses it. See [allowed combinations](../../docs/ROUTING-AND-CONFIG.md#residency-and-admission).

## Model catalog

The router lists 11 IDs served by 9 engine processes. No backend is preloaded.

| Model ID | Inference workflow |
| --- | --- |
| radiance-glimmer | Muse Glimmer 30B adaptive M2XFP4/DFlash2; text/tools/reasoning, standalone |
| radiance-swift | Swift MXFP4/DFlash2, full 262144-token context |
| krea2 | Krea Turbo Q4, three LoRAs, Mac text encoder |
| krea2-skye | An ID of the `krea2` process, not a process of its own: the router sets `lora_profile: skye` when the request names no `lora_profile` (`filters.setParamsByID`, `lora_profile?`; trigger word `rlyskye`). A request on it that sends explicit `loras` gets 400 (a profile and explicit LoRAs together); use `krea2` for that |
| qwen-image | Qwen Image 2.1 Q4 generation and editing |
| qwen-edit | An alias of the `qwen-image` process (same weights and flags); send edits to `/v1/images/edits` |
| kroma-031 | Kroma 0.3.1 Q4 text-to-image |
| kroma | Kroma 0.3 text-to-image, with CPU text encoder |
| kroma-enhance | Kroma 0.3 image-to-image refinement: redraws a source picture's fine detail at the same size (see below) |
| krea2-edit | Grounded identity edit and reference-model patch. LoRA profile `edit` is the identity adapter only |

The router lists only models that run: the ten disabled entries (Flux2, MOSS, Z-Image, the Anygles
pair, FireRed, ESRGAN, Spaceship and the two LTX video workflows) were removed on 2026-11-14, with
their profiles and their MCP workflows. The legacy aliases were removed on 2026-11-13. Since
2026-11-15 two pairs share a process because one engine serves both: `krea2-skye` (a parameter set
on `krea2`) and `qwen-edit` (an alias of `qwen-image`); the fixed-sampling Swift IDs
(`radiance-swift-ftp`, `-ftp-nothink`) are parameter sets on `radiance-swift`. All are listed in
`/v1/models` (`includeAliasesInList`) and the MCP adapter uses the same names. Two Krea processes
never fit on the card together, so the merge costs only the delta rebuild (about 8-14 s) when a
loaded Krea switches between the default and Skye stacks.

Not merged, because the engine fixes the pipeline at load from the model name: `kroma` and
`kroma-enhance` (same `kroma-enhance.rad`; an engine named `kroma-enhance` refuses
`/v1/images/generations` and one named `kroma` refuses edits), and `krea2` and `krea2-edit`
(same `krea2-edit.rad`; identity-edit mode is a load-time setting). Serving both from one process
needs an engine change: choose the Kroma enhancement / Krea identity path per request by endpoint.
`kroma-031` is other weights. The profiles `native-krea2-skye.json` and `native-qwen-edit.json`
are no longer referenced by `model-profiles.json`.

Since Stage 4 of the memory pressure manager (2026-11-15) the matrix is one co-resident set
(`co-resident: krea2-edit & krea2 & ... & radiance-swift`, generated by
`scripts/radiance_profiles.py sync` and `scripts/inference-mode.py`): every model may be resident
with any other and the router never evicts one for another. The engines decide among themselves
through the board in `/dev/shm/radiance-mem` (docs/MEMORY_PRESSURE.md §5): an engine that needs
memory (at startup, or for a KV chunk) has the others give back free KV chunks and park idle KV to
host first; when that cannot cover it, the least recently used idle engine stops itself and comes
back on its next request. The rollback (`scripts/inference-mode.py shared --mem-manager off` with
`mem-manager = off` in radiance.conf) restores the exclusive matrix, where every model is an
exclusive workflow and loading one evicts whatever was resident. See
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

- `config.yaml`: public model IDs, aliases and per-ID parameter sets, readiness paths, the
  co-resident matrix set and API keys.
  Its `cmd`/`env` values are generated: after editing a profile run
  `python3 scripts/radiance_profiles.py sync` (`sync --check` verifies).
- `model-profiles.json`: which profile each model ID launches in `config.yaml`.
- `gpu-policy.json`: lease policy the engine reads through `--gpu-policy`, only in the rollback
  configuration (`mem-manager = off`); removed in Stage 4b.
- `profiles/radiance-swift.json` and `profiles/radiance-glimmer.json`: native weights, context/headroom, queue bound,
  response choices, batching and reasoning settings.
- `profiles/native-*.json`: native C++ commands, model bounds and auxiliary configuration.
- `llama-swap.service`: supervises the router and all descendants. Competing legacy
  standalone inference units remain disabled and conflict with it.

Native model selection, sampling and request bounds live in the release profile
and C++ backend. Mac text/vision encoding and VAE are HTTP auxiliaries.
The Python launcher package, its ComfyUI compatibility services and the Python
inference workers were retired; GPU lease admission is part of the engine.

With `mem-manager = on` (radiance.conf) no lease flag is generated, and each model's
`concurrencyLimit` is the engine's `--max-queued-requests` plus `--max-waiting-requests`, so the
router never queues ahead of the engine: the engine queues in arrival order and answers 429 with
Retry-After past its bound. With `mem-manager = off` (rollback),
profile keys become engine flags when the command is generated
(`scripts/radiance_profiles.py`): `dynamic_gpu_policy` -> `--gpu-policy PATH`;
`peak_vram_mib` on a `radiance-image` profile with a policy -> `--gpu-peak-mib N`;
`image_first_virtual_kv: true` -> `--image-first-virtual-kv`; `shared_gpu_memory`
-> `--shared-gpu-device PATH --shared-gpu-min-headroom-mib N`. `{root}` is the
repository root and `{port}` becomes llama-swap's `${PORT}`.

Native concurrency and KV limits come from the active profile and `/server_info`.
`scripts/radiance-capacity.py` reports each resident engine's queue and memory (the router's
`/capacity` went with the fork). A profile edit reaches a worker only through a regenerated
command: render the configuration again, then restart the router as in
[Applying a configuration change](#applying-a-configuration-change); that restarts every engine.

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

Upstream llama-swap routes `/v1/images/edits` as multipart only: a JSON edit (`images` as data
URLs) sent there gets 400 `expects multipart/form-data`. Send JSON edits to
`/upstream/<model>/v1/images/edits` (aliases work there too); the engine accepts both forms.
`setParamsByID` rewrites JSON bodies only, so `krea2-skye`'s default profile applies to
`/v1/images/generations`, which is JSON.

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

The router is **unpatched upstream llama-swap**, the release pinned in `upstream.json`
(v273, SHA-256 from the release's checksums file). Until 2026-11-15 it was a fork
(`main+f803258` plus `radiance-discovery.patch`); see [Upstream router and rollback](#upstream-router-and-rollback).

```sh
python3 scripts/setup-llama-swap.py                  # download, verify, validate active.yaml; installs nothing
python3 scripts/setup-llama-swap.py --install        # ... and replace runtime/llama-swap/llama-swap atomically
python3 scripts/setup-llama-swap.py --release v274   # pin a newer release (reads its checksums), then as above
runtime/llama-swap/llama-swap -config runtime/llama-swap/active.yaml -validate
python3 scripts/radiance_profiles.py sync --check
python3 -m unittest discover -s tests/inference -t tests/inference -v
LLAMA_SWAP_BIN=/path/to/candidate python3 -m unittest discover -s tests/inference -t tests/inference -p 'test_matrix.py'
```

`--install` keeps the binary it replaces as `llama-swap.previous-<version>` and never
signals the router: a new binary runs from the next planned `systemctl restart llama-swap`
(which restarts every engine; see below). `test_matrix.py` runs the router binary with CPU
fake workers: the co-resident set never evicts, `krea2-skye`/`qwen-edit` reach their shared
processes, and `concurrencyLimit` admits that many at once and answers 429 past it.

These commands never start or restart inference services; the tests need only the system
Python with PyYAML. `python3 scripts/radiance_profiles.py show <profile>` validates a profile
and prints its `cmd` and `env` without launching.

The host cutover command `sudo bash scripts/deploy-llama-swap.sh` is disruptive.
It saves the unit inventory, stops/disables competing legacy inference units,
stops old image containers, installs the router unit and starts it. Do not use
that script merely to apply a profile edit.

## Upstream router and rollback

On 2026-11-15 at 13:10 UTC the live router moved from the fork to upstream v273 (an idle
restart: Swift restarted, warm in 18 s). Checked after the switch: `/health`, the
13-ID `/v1/models` (401 without a key), Swift chat, streaming and `radiance-swift-ftp-nothink`
through :8000, a `kroma-enhance` edit (200, 10.5 s cold) with Swift staying resident under the
same PID (the memory manager parked 3.1 GiB of Swift's state slots for it; the router stopped
nothing), `/upstream/radiance-swift/admin/mem` and `/admin/memory` 403 `loopback_only`,
`/upstream/kroma/admin/mem` 409 without loading kroma, engine output in `journalctl -u llama-swap`,
and the MCP adapter restarted against the new `/v1/models`.

Kept for rollback, in `runtime/llama-swap/`:

| File | What |
| --- | --- |
| `llama-swap.fork-f803258-radiance` | the fork binary (`main+f803258+radiance-graceful-reload`); also `llama-swap.previous-main+f803258+...` |
| `active.pre-upstream-20261115T131023Z.yaml` | the fork's last live config (krea2-skye and qwen-edit as processes, `encoderOrigins`) |

Roll back (restarts the router and every engine; do it when Swift is idle):

```sh
sudo deploy/llama-swap/rollback-to-fork.sh            # newest active.pre-upstream-*.yaml
# by hand, the same steps:
flock /tmp/radiance-deploy.lock sh -c '
  cd /opt/radiance/runtime/llama-swap &&
  ./llama-swap.fork-f803258-radiance -config active.pre-upstream-20261115T131023Z.yaml -validate &&
  cp -a llama-swap.fork-f803258-radiance llama-swap.tmp && mv -f llama-swap.tmp llama-swap &&
  cp -a active.pre-upstream-20261115T131023Z.yaml active.yaml &&
  systemctl restart llama-swap'
curl -fsS http://127.0.0.1:8000/health
```

The fork's source patch and build script were removed from the tree after the switch passed;
they are in git history (`deploy/llama-swap/radiance-discovery.patch`, `build.json`,
`scripts/build-llama-swap.py`, before commit "Router: drop the fork patch").

### What the fork had, and where each piece went

| Fork feature | Upstream v273 | Decision |
| --- | --- | --- |
| Matrix sets, `evict_costs` | upstream | kept: one co-resident set |
| `filters.setParamsByID` (with `key?` set-if-undefined) | upstream; its IDs are listed and routed as aliases | kept: fixed-sampling Swift IDs, `krea2-skye` |
| `upstream.ignorePaths` | upstream | kept (`^/admin/mem`, `^/admin/memory$`, `^/server_info$`, `^/internal/critic/`) |
| `logToStdout`, `store`, `captureBuffer`, performance | upstream | kept |
| `capabilities:` in the config (image models' in/out) | upstream (`/v1/models`, UI model classes) | kept for the image models |
| Radiance capability prober (tools, reasoning, limits, live context in `/v1/models`) | not upstream; upstream's default prober recognises `owned_by: radiance` and reads the context from `/v1/models` | dropped; no consumer found in the repo or the MCP adapter. Clients read `/upstream/<model>/server_info` of a resident model |
| `GET /capacity` aggregator (read `/server_info`, `/load`, `/admin/memory`) | not upstream | dropped; no consumer besides docs and agent notes. `scripts/radiance-capacity.py` reads the board and each engine's `/capacity` and `/admin/mem` on loopback |
| `encoderOrigins` + `POST /encode/{id}`, `POST /vae`, `/vae/unload`, VAE unload on `/unload` | not upstream | dropped: the engines' `--image-aux-config` files already call the Mac (192.168.2.249:8199/8201) directly; Mac clients go to the Mac. `/unload` no longer unloads the Mac VAE registry: `POST http://192.168.2.249:8199/vae/unload` does |
| `/v1/images/edits` accepted as JSON (`images` data URLs) | upstream treats it as multipart only (400 for JSON) | multipart through `/v1/images/edits` (the MCP adapter sends multipart); JSON edits through `/upstream/<model>/v1/images/edits`. Proposal: `upstream-proposals/json-image-edits.md` |
| `concurrencyLimit` waits instead of 429; global limit waits | upstream answers 429 + `Retry-After: 1` past the limit | upstream behaviour is what we want now (see the boundary section) |
| Unload re-queues waiting callers instead of failing them | upstream fails them | nothing to do: the router never unloads (co-resident set, no TTL) |
| Reload adopting unchanged workers, reload gate | upstream reload restarts every engine | proposal: `upstream-proposals/graceful-reload.md`; until then reload = restart |
| Reload skips startup preloads | n/a | no preloads configured |
| Per-model timeouts | upstream (`timeouts.responseHeader` default 0) | unchanged, none set |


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

Glimmer is in the co-resident set like every model; its startup claim stops whatever idle engine
it needs the card from (in the rollback matrix, `+auto:orphans` gives it standalone residency). Swift retains its existing engine/profile and shared-image policy.
The deleted Qwen alternative is absent from the catalog and its old profile is
disabled. The Glimmer cutover preserved router PID and credentials. See
[the runbook](../../TASKS.md) and
[validation receipt](../../docs/glimmer-validation.json).

## Applying a configuration change

Render, validate, then restart, holding the deploy lock other agents use:

```sh
flock /tmp/radiance-deploy.lock sh -c '
  cd /opt/radiance && cp -a runtime/llama-swap/active.yaml runtime/llama-swap/active.pre-change-$(date -u +%Y%m%dT%H%M%SZ).yaml &&
  python3 scripts/inference-mode.py shared --output runtime/llama-swap/active.yaml.next &&
  runtime/llama-swap/llama-swap -config runtime/llama-swap/active.yaml.next -validate &&
  mv runtime/llama-swap/active.yaml.next runtime/llama-swap/active.yaml &&
  systemctl restart llama-swap'
```

Upstream has no graceful reload: `systemctl reload llama-swap` (SIGHUP) builds the new
configuration, switches to it and shuts the old one down, which stops **every** engine, unchanged
or not, cutting off any request in flight; a restart does the same. So apply a change only when
the engines are idle (`scripts/radiance-capacity.py --brief`: `in_flight 0 waiting 0`), send one
warm Swift request afterwards, and restore the copy if `/health` does not pass within about three
minutes. File watching stays off (`-watch-config=false`). The fork's reload, which kept unchanged
workers and their KV, is written up for upstream in `upstream-proposals/graceful-reload.md`.

A rebuilt engine binary is picked up by each engine at its next start; restarting the router
restarts them all.

## Engine output and the router's drop-in

`logToStdout: proxy,upstream` (config.yaml) sends every engine's output to the journal as well as
the in-memory `/logs/stream/upstream` buffer: `journalctl -u llama-swap` keeps a failed start's
error. The unit's drop-ins live in `llama-swap.service.d/` here and `scripts/deploy-llama-swap.sh`
installs them. `30-vae.conf` (the Mac VAE origins for the fork's `/vae` proxy) is unused by
upstream llama-swap; it stays installed until its removal is approved.

## Boundary: router and radiance

**The router routes; radiance decides memory, queueing and admission.**

| llama-swap (upstream, unpatched) | radiance |
| --- | --- |
| Public endpoint :8000, API keys, model IDs, aliases and per-ID parameter sets | Admission: a FIFO of `--max-queued-requests`, then up to `--max-waiting-requests` waiters in arrival order, then 429 + Retry-After |
| Starting an engine on its first request, and again after it exits | Continuous batching (`--max-num-seqs`) for text; one generation at a time for an image engine, the rest queued in order |
| Proxying, request filters, logs (`journalctl -u llama-swap`, `/logs/stream/upstream`), activity, UI | Memory: the board in `/dev/shm/radiance-mem`, parking idle KV, and as a last resort telling the least recently used idle engine to exit (docs/MEMORY_PRESSURE.md §5) |

How upstream v273 treats concurrent requests to one model (`internal/router/scheduler/fifo.go`,
checked in its source and with `tests/inference/test_matrix.py`):

- **No serialising.** A request for a ready model is handed to the engine at once; the router
  holds up to `concurrencyLimit` requests per model in flight together (per process: requests for
  `krea2-skye` count against `krea2`). Requests that arrive while the engine starts wait for it to
  be ready and are then all forwarded; that is the only router-side wait.
- **429 past the limit, no router queue.** Request number `concurrencyLimit + 1` gets 429 with
  `Retry-After: 1` immediately. `concurrencyLimit` is generated as the engine's
  `--max-queued-requests + --max-waiting-requests` (Swift 24 + 32 = 56, Krea/kroma 4 + 32 = 36,
  qwen/kroma-031/kroma-enhance 32 + 32 = 64), the point where the engine itself answers 429, so the
  router neither queues ahead of the engine nor rejects a request the engine would have queued.
  (The fork waited instead of answering 429; with the engine's own bounded FIFO that wait is no
  longer wanted.) No global `concurrencyLimit` is set.
- **No eviction by name.** The matrix is one set with every model AND-joined (`co-resident`), and
  matrix sets have subset semantics, so `EvictionFor` is empty for every request: loading an
  image model never stops Swift through the router. `ttl: 0` and `globalTTL: 0`: no idle unload.
  The router stops engines only on `/unload`, `/api/models/unload*`, a restart or a reload.
- **An engine that exits on its own** (the memory manager's last resort) leaves the router's
  running set; its next request starts it again.

`ignorePaths` does not hide a path: it only stops a request under `/upstream/<model>/` from
starting a stopped model (409). `/admin/mem` and its orders, and `/admin/memory`, stay private
because the engine refuses them unless the connection is direct loopback without
`X-Forwarded-For`, and the router's upstream proxy always sets that header (403 `loopback_only`).

`/capacity` is no longer a router endpoint: `scripts/radiance-capacity.py` gives the same picture
from the engines (queue and memory), and each engine answers `GET /capacity` itself
(`/upstream/<model>/capacity` for a resident model).
