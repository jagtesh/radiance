# Inference routing and configuration

Current operating guide for `/opt/radiance` on LinuxMacan, checked **2026-10-26
(UTC)** against repository configuration and the running services.
llama-swap is the public entry point and inference lifecycle owner. The earlier
Lucebox/shared-ComfyUI deployment is retained in
[the legacy reference](ROUTING-AND-CONFIG-LEGACY.md), not used by this stack.

## Current state at a glance

| Item | Current state |
| --- | --- |
| Public router | Running upstream `main` (`f803258`) + Radiance discovery adapter, port 8000 |
| Browser app | `http://192.168.2.191:8000/ui/` |
| OpenAI API base | `http://192.168.2.191:8000/v1` (loopback equivalent locally) |
| Catalog | 20 live canonical IDs: two Radiance LLMs and 18 Python media workflows |
| MCP compatibility | Original `:4206/mcp` and `:4209/mcp` URLs restored by `radiance-mcp.service`; existing MCP Basic credential retained |
| GPU | AMD Radeon AI PRO R9700, approximately 32 GiB VRAM |
| Residency policy | Swift + one selected light image backend; light image sets without Swift; Glimmer and other workflows run alone |
| LLM context | Swift 262144; Glimmer 131072; model defaults, FP8 KV, one sequence |
| Remote encoding | Existing Mac services at `192.168.2.249`, tunneled on ports 8199–8202 |
| Monitoring | Built-in Performance tab, JSON `/api/performance`, Prometheus `/metrics`; 5-second polling |
| Legacy stack | Standalone ComfyUI/Radiance/Lucebox units disabled; legacy MCP/media containers stopped with restart policy `no` |

After the authorized restart on 2026-10-26, llama-swap was healthy on
`main+f803258+radiance`, PID 2738432, with 20 models and no resident backends.
Models load on demand. Swift was resident during the earlier metadata audit;
the requested restart retired that process and discarded its KV cache.
Model residency changes with requests and manual
load/unload operations; use the app or `/running` for the live state.

Muse Glimmer has replaced the deleted Qwen alternative. `radiance-glimmer`
(aliases `glimmer`, `muse-glimmer-30b`, `glimmer-dflash2`) loads our native adaptive
M2XFP4/DFlash2 archive from pinned Unsloth Q5 inputs. The initial service supports
text, tools and reasoning; vision weights are staged but the native vision path
is not integrated. It runs alone, outside Swift's shared image matrix. See the
[Glimmer runbook](GLIMMER-RADIANCE.md) and [validation receipt](glimmer-validation.json).
The old Qwen profile is disabled and its provenance retained.

Browser HTTP Basic login accepts username `admin` and a configured API key as the
password. API clients use `Authorization: Bearer <API key>`. Keys are held under
`apiKeys` in [the router configuration](../deploy/llama-swap/config.yaml); their
values are not reproduced here.

## Architecture and ownership

```text
Existing MCP clients -> thin MCP adapter (:4206/:4209, existing auth)
                       -> llama-swap media APIs

HTTP clients (LLM, image/edit, explicit video API)
  -> llama-swap (model IDs/aliases, dispatch, readiness, process residency)
    |-- LLM -> Radiance inference server
    |           |-- native admission queue, scheduler and cancellation
    |           `-- generation, context allocation and in-process KV cache
    `-- Image/video -> Python workflow service
                       |-- bounded queue, deadlines and cancellation
                       `-- private PyTorch worker (pipes)
                           -> workflows/*.py (explicit workflow sequence)
                             -> models/*.py (reusable inference operations)
                               -> shared inference libraries and kernels
                               -> local or existing remote Mac encoders
```

Radiance and the media services are sibling branches directly below llama-swap.
The Radiance launcher resolves its JSON profile and uses `exec` to become the
native server; it adds no HTTP workflow layer or second LLM inference queue.

| Owner | Responsibility |
| --- | --- |
| llama-swap | Catalog/aliases, proxy admission limits, dispatch, readiness, backend startup/shutdown and allowed residency combinations |
| MCP adapter | Tool protocol, uploads/download links, durable job/retry records; calls router APIs and owns no inference queue or GPU model process |
| Radiance | LLM admission queue/scheduler, generation/cancellation, context allocation and in-memory KV cache |
| Media workflow service | Per-service bounded inference queue, deadlines, cancellation, private worker lifecycle and completed media responses |
| Python workflow | Explicit sequence of adapters, conditioning, sampling and decoding; sits above the model engine |
| Model engine/shared modules | Reusable inference operations, loaders, kernels, tensor transport and process/API infrastructure |
| Local/Mac encoder | Conditioning or prompt expansion requested by its workflow; does not own Radiance's cache |
| systemd | Supervise llama-swap and descendants; keep competing legacy units disabled |

There is no extra gateway, GPU mode controller, JSON recipe interpreter, shared
ComfyUI server or ComfyUI execution queue. Each media worker calls inference
libraries directly. Model selection is fixed by its Python workflow; clients do
not submit graphs or arbitrary checkpoint/LoRA paths.

## Configuration and source map

| Concern | Source of truth |
| --- | --- |
| Public IDs/aliases, allowed combinations, API keys, monitoring | [deploy/llama-swap/config.yaml](../deploy/llama-swap/config.yaml) |
| Radiance weights, context/headroom, batching, native queue and reasoning | [profiles/radiance-swift.json](../deploy/llama-swap/profiles/radiance-swift.json) |
| Media workflow module, interpreter/library paths, queue/deadline settings | `deploy/llama-swap/profiles/pytorch-*.json` |
| Explicit model/LoRA/conditioning/sampling choices | [inference_service/workflows/](../inference_service/workflows/) |
| Reusable model engines and operations | [inference_service/models/](../inference_service/models/) |
| Shared API, admission and worker infrastructure | `inference_service/common.py`, `pytorch.py`, `pytorch_worker.py`, request modules and `engine_guard.py` |
| Shared library bootstrap, memory startup, tensor transport and helpers | `inference_service/torch_runtime.py`, `comfy_memory.py`, `text_generation.py` |
| Router system unit | [deploy/llama-swap/llama-swap.service](../deploy/llama-swap/llama-swap.service), installed at `/etc/systemd/system/llama-swap.service` |
| MCP compatibility config/service | [deploy/mcp/config.json](../deploy/mcp/config.json), [radiance-mcp.service](../deploy/mcp/radiance-mcp.service), [mcp_adapter/](../mcp_adapter/) |
| Mac tunnel | `/etc/systemd/system/qwen-mac-encoder-tunnel.service` |
| Mac encoder deployment | `~/code/qwen-remote-encoder/` on the Mac; existing launch agents |
| Existing inference libraries/model files | `/code/ComfyUI/`, including `models/diffusion_models/`, `text_encoders/`, `vae/`, `loras/` and selected custom-node inference implementations |

Deployment settings live in versioned config files. Workflow/model composition
is readable Python, not JSON recipes. The active Radiance profile does **not**
read `deploy/swift-abliterated.conf`: that file and `start.sh` belong to the
standalone launcher path. Do not start that path alongside the router.

Our engines/workflows are committed in this repository. They still import the
installed ComfyUI inference libraries, custom loaders and kernels, and use its
ROCm Python environment. Extracting those remaining dependencies is deferred;
ComfyUI's HTTP server, UI, graph executor and history are not part of serving.

## Configured model and workflow catalog

The live catalog contains 20 services, including `radiance-glimmer`, after the
2026-10-25 Glimmer replacement. Router PID 2068841 was preserved by SIGHUP. Swift
was explicitly unloaded for the authorized GPU tests, discarding its KV cache. The live API on port
8000 contains no Heretic. A reported three-model/Heretic view still needs its
exact browser URL identified; it is not the catalog returned by this router.

Canonical IDs are the `model` values accepted by the router. Aliases share the
same canonical backend process rather than loading duplicate copies.

| Canonical ID | Compatibility aliases | Engine/workflow and encoder location |
| --- | --- | --- |
| `radiance-glimmer` | `glimmer`, `muse-glimmer-30b`, `glimmer-dflash2` | Muse Glimmer 30B adaptive M2XFP4/DFlash2, native Radiance; text/tools/reasoning, standalone |
| `radiance-swift` | `swift-abliterated` | Swift MXFP4/DFlash2, native Radiance |
| `kreation` | `krea2`, `comfy-krea2` | Krea2 Q4, three-LoRA sequence; Mac encoder |
| `kreation-full` | — | Original FP8 Krea2, three LoRAs; local encoder |
| `qwen-image` | `comfy-qwen-image` | Qwen Image 2.1 Q4 generation; Mac encoder |
| `qwen-edit` | `comfy-qwen-edit` | Qwen Image 2.1 Q4 editing; Mac encoder |
| `flux2` | `flux2-klein-4b`, `comfy-flux2` | Flux2 Klein Q4; Mac encoder |
| `kroma-031` | `comfy-kroma` | Kroma 0.3.1 Q4; Mac Krea2 encoder |
| `kroma` | — | Original Kroma 0.3; local CPU encoder |
| `kroma-enhance` | — | Kroma source-image enhancement; local CPU encoder |
| `moss` | `moss-image-sft`, `comfy-moss` | Moss SFT INT8, single-layer guidance; Mac encoder |
| `z-image` | `z-image-turbo`, `zimage` | Z-Image Turbo INT8; local CPU Qwen3 encoder |
| `krea2-edit` | — | Krea2 identity/grounded editing; local encoder |
| `krea2-anygles` | — | Krea2 camera control with MoGe/SAM; local encoder |
| `krea2-anygles-loras` | — | Camera control with alternate LoRA stack; local encoder |
| `firered-edit` | — | FireRed 1.1 Lightning editing; local encoder |
| `esrgan-upscale` | — | Alpha-preserving 4x ESRGAN; no text encoder |
| `spaceship` | — | Krea2 generation, optional Darkbrush/prompt expansion; local encoder |
| `ltx-text-video` | — | LTX 2.5 two-stage text-to-audio/video; both encoders local |
| `ltx-image-video` | — | LTX 2.5 two-stage image-to-audio/video; both encoders local |

Three preserved profiles are disabled and excluded from the public catalog:
`chroma-hd`, `qwen-image-local`, `qwen-edit-local`. Their original checkpoints
were deleted. They refuse direct launch. Current Qwen Image 2.1 exists as
`qwen-image-2.1-UC-Q4_0.gguf`; its generation/editing workflows remain enabled.
The disabled local variants refer to the separate deleted INT8 checkpoint.

For exact checkpoint names, adapters and workflow defaults, see
[Python workflow inventory](PYTORCH-WORKFLOWS.md) and the corresponding Python
module. Z-Image follows the installed Turbo blueprint's eight-step sampler path;
its `z_image_turbo_bf16.safetensors` legacy filename is a symlink to the installed
INT8 ConvRot weights, which the Python workflow names explicitly.

## Allowed coexistence and manual control

`routing.router.settings.matrix` in `config.yaml` defines the allowed sets.
Only requested models start; a set does not preload all its members.

| Mode | Allowed resident backends |
| --- | --- |
| Radiance plus light image | `radiance-swift` + one of `qwen-image`, `qwen-edit`, `kreation`, `moss`, `z-image` |
| Light images without Radiance | Any subset of `kreation`, `moss`, `z-image`, plus either `qwen-image` or `qwen-edit` |
| Glimmer LLM | `radiance-glimmer` alone; selecting it evicts all other backends |
| Other image/video workflows | One backend alone; other backends are evicted |

Qwen generation/editing are alternatives because separate services duplicate the
same model weights. Flux2 and Kroma 0.3.1 use Mac encoders but remain outside the
current light-model allowlist. Encoder location alone does not determine policy.

Radiance's eviction cost is 100. With Radiance resident, requesting a second light
image backend replaces the previous image backend rather than evicting the LLM.
To use two image backends instead, choose Radiance's **Unload** control in the
llama-swap app, then load/request the image models. The API equivalent is
`POST /api/models/unload/radiance-swift` with the configured Bearer key.
A later LLM request can start Radiance again and retain only one light image
backend; manual unload does not block new LLM requests.

Idle unloading is disabled (`globalTTL: 0`, per-model `ttl: 0`). Each service keeps
its own inference queue. Allowed residency is not a GPU partition or a guarantee
that arbitrary simultaneous resolutions/prompts fit: PyTorch may offload weights
to host memory, and larger simultaneous work can exceed available memory.

Representative validation passed: Qwen Image 2.1 generated a default 1024x1024,
25-step image in 49.290 seconds while Radiance's PID and full 262144-token KV
capacity remained unchanged. Z-Image passed standalone default generation.
All matrix transitions passed CPU tests with the real pinned router. Exhaustive
GPU testing was deliberately stopped at the operator's request; remaining
combinations and full-window LLM prefills have not been validated. See
[coexistence policy and evidence](COEXISTENCE.md).

## Queues, cancellation and failure boundaries

Radiance's profile permits five unfinished requests, one executing sequence,
one response choice and 2048 maximum batched tokens. Its native scheduler owns
LLM inference queuing; llama-swap's proxy concurrency limit is separate.

Media services default to one active request plus four waiting, a 120-second
queue wait and a 15-second upload deadline. Execution deadlines are 900 seconds
for ordinary images, 1800 for camera/spaceship/Z-Image, and 3600 for video.
Exact values live in each service profile.

A queued cancellation does not submit inference. Active media cancellation,
timeout, inference/protocol failure or shutdown stops the private worker before
releasing admission. The service then fails readiness; it does not silently
retry generation or respawn the worker. Unload that model through llama-swap and
request it again to recover. The system unit uses `OOMPolicy=continue`; private
workers default to configurable `oom_score_adj: 500`, preferring the large worker
as the OOM victim. This contains worker failures without guaranteeing survival
under every host-memory failure.

## Radiance context, memory and KV cache

Native tool-call constraints belong to Radiance's chat/grammar/sampler layers.
The configurable `--tool-strict-level` policy and per-tool `function.strict`
support are documented in [schema-constrained tool decoding](TOOL-CONSTRAINED-DECODING.md),
including the supported schema subset, host tests and deployment status.

The earlier 1.3 resident process was retired by the authorized 2026-10-25 catalog
reload; its KV cache is gone. Swift's previously selected engine is 1.12.0,
with its executable and plugins in `build/radiance-1.12-m2xfp`. Both LLM launch
profiles now stage `build/tool-strict-pinned/bin/radiance` with tool strictness
policy `function` for their next ordinary load. Their model-specific plugin
homes remain `build/radiance-1.12-m2xfp/radiance_home` (Swift) and
`build/glimmer-pinned/radiance_home` (Glimmer). Existing processes retain their
loaded executable and KV cache. The original
`build/bin` / `build/radiance_home` bundle remains the rollback. No router reload
or backend restart is part of staging the update. See the
[engine runbook](RADIANCE-ENGINE-UPDATE.md) and
[feature-by-feature rebase audit](RADIANCE-REBASE.md).

The active profile selects
`models/swift-abliterated/swift-1.5-abliterated-mxfp4-df2.rad`, tensor parallelism
1, `--max-model-len 0` (model training context, currently 262144), 6144 MiB GPU
headroom, FP8 KV and medium reasoning effort. There is no separate artificial
114688-token limit in the active stack.

The measured attention pool has 16384 blocks of 16 tokens, exactly 262144 tokens
and 8 GiB. Hybrid recurrent/conv and draft state bring total KV allocation to
about 8.31 GiB. Startup receipts and `/server_info` remain the authority for a
particular process; configured context and tested maximum-length inference are
different claims. Headroom is space Radiance leaves unclaimed in its budget,
not a reservation granted to another service.

Radiance owns its KV cache inside its process. Keeping that process alive across
an allowed image switch retains the cache; stopping/unloading/restarting it
loses in-memory KV. A router that stays running does not preserve a backend it
retires. A client pause does not make process replacement cache-preserving.

The profile leaves the host prefix-cache tier disabled. The new 1.12 engine
uses `--prefix-cache-mib` for its host tier and explicitly sets
`--prefix-cache-ttl 0` to preserve idle cached conversations. Router process TTL
is a separate setting. It also pins eight recurrent-checkpoint slots at interval
2048, preserving the old bound instead of upstream's new automatic slot sizing.
The 1.3 process's older `--prefix-cache-host-mib`, `--prefix-cache-disk-mib` and
`--prefix-cache-dir` flags are not the 1.12 configuration API. A hybrid session
also needs its recurrent checkpoint; persistent restoration and cache-preserving
redeploy remain unvalidated. See [the serving guide](GUIDE.md#48-host-tier-for-finished-conversations).

## API and monitoring

### Radiance metadata ownership and discovery

**Radiance is the source of truth for its loaded deployment.** The two LLM
entries in `deploy/llama-swap/config.yaml` have no duplicated `capabilities`
block. Context, encoders and generation settings remain in their JSON launch
profiles; the running engine reports the resulting capabilities through HTTP.

| Information | Authoritative Radiance API field |
| --- | --- |
| Loaded context | `/server_info`: `server.max_model_len` |
| Image/video/audio input, text/media output, tools, reasoning, grammar, logprobs | `/server_info`: `capabilities` |
| Inference concurrency and separate output cap | `/server_info`: `server.max_num_seqs`, `server.max_tokens_cap` |
| Parallel tool support | `/props`: `chat_template_caps.supports_parallel_tool_calls`, combined with tools support and concurrency > 1 |

The router's Radiance discovery adapter reads `/v1/models` to identify the
engine, then `/server_info` and `/props` when the backend becomes ready. It
caches the result and renders it in public `GET /v1/models`. It does not send
inference probes, rewrite requests or change Radiance settings. The configured
SQLite `store.path` preserves discovery while models are unloaded and across
router starts. Before the first successful probe, an unloaded model has no
discovered capability claims. Each ordinary backend load refreshes the facts;
cached facts describe the last successful load, not future profile edits.

The public model card carries input/output modalities, context, feature flags,
`max_input_tokens`, `max_output_tokens`, and a `limits` object. Input/output
maxima are upper bounds in **one shared window**: the fully rendered input
(including history, tools and media tokens) plus generated reasoning and answer
must fit. With context C, input can use at most C−1 tokens to leave one output
token; output can use at most the remaining context, further bounded by the
request budget and any separate server cap. A null `output_tokens_cap` means
no separate cap, not unlimited context. This is deployment capacity, not a
claim that maximum-length generation or quality has been benchmarked.

The audit found Swift's backend reports image/video input and no audio input,
but the old router advertised text-only. Glimmer's deployed native archive is
text-only; downloaded vision weights do not enable its encoder. Swift's older
binary also reports the template's parallel-tool flag as true at concurrency 1;
the adapter checks actual concurrency and advertises false. Glimmer's native
`/props` already advertises false. No new image/video inference test was run.

This gap exists in both v266 and upstream `main` as checked on 2026-10-25;
updating alone does not fix it. The compatibility patch is
`deploy/llama-swap/radiance-discovery.patch`. `deploy/llama-swap/build.json`
tracks upstream `main`; `python3 scripts/build-llama-swap.py --refresh --install`
resolves the branch, verifies the reviewed patch, tests and atomically installs
the executable with a rollback copy. It never restarts or signals services.
The resolved SHA and archive digest record each build, rather than permanently
holding updates at v266. The original release receipt remains `upstream.json`.

**Active since the authorized restart on 2026-10-26:** the running API reports
`main+f803258+radiance`, and its executable digest matches the tested build.
The persistent SQLite store is active. Each model's metadata is discovered on
its next normal ready event; no extra GPU model loads were performed during
restart verification. SIGHUP alone cannot load new Go code and can retire
backends, so future executable updates also require a planned start.

The [validation receipt](../deploy/llama-swap/metadata-validation.json) tracks
the build, completed checks, authorized restart and live health/version checks.
Go development and race suites passed, as did the UI build and private CPU
tests for metadata, request forwarding, cache persistence and residency rules.
The optional `staticcheck` executable was unavailable. No GPU inference test
or exhaustive real-model coexistence test was run for this change.

The patch is prepared for upstream review, but no issue or PR was submitted.
Upstream's [contribution rules](https://github.com/mostlygeek/llama-swap/blob/f803258d1c538d3374827d436f2ca90ddcd85d9e/CONTRIBUTING.md)
require humans to open and write issues/PRs, and a PR must reference an existing
issue. The code patch and tests are available for that human-led submission.

### Logging and request captures

Router logging is configured in `deploy/llama-swap/config.yaml`: `logLevel: info`
keeps operational diagnostics, and `captureBuffer: 0` disables request/response
captures (including prompt and generated text) in the Activity view. Activity
metrics, token counts, timings and GPU monitoring remain available. This does
not filter backend stdout/stderr; the Radiance profiles use the default info
level, where prompt text is not logged. Avoid debug/trace logging for those
backends when content logging is unwanted.

These logging settings became active at the authorized restart on 2026-10-26.
Request/response capture is disabled, while operational logs and activity/GPU
metrics remain enabled. Config watching remains disabled; future edits require
a planned reload/start, which can retire backends and discard their KV caches.

| Use | Endpoint / contract |
| --- | --- |
| Existing image/video MCP clients | `http://192.168.2.191:4206/mcp` or `:4209/mcp`, unchanged MCP Basic credentials |
| LLM chat | `POST /v1/chat/completions`, model `radiance-swift` or alias; streaming supported |
| Image generation | `POST /v1/images/generations`, JSON `model`, `prompt`, optional `seed`, `size`, `steps` |
| Edits/camera/upscale | `POST /v1/images/edits`, multipart model/image/prompt plus workflow-specific controls |
| Text-to-video | `POST /upstream/ltx-text-video/v1/videos`, JSON |
| Image-to-video | `POST /upstream/ltx-image-video/v1/videos`, multipart image |
| Catalog / live residency | `GET /v1/models` / `GET /running` |
| Manual unload | `POST /api/models/unload/<canonical-id>` |
| Router health | `GET /health`; does not prove every model is loaded or healthy |
| GPU/system performance | App Performance tab; `GET /api/performance`; `GET /metrics` for Prometheus |

Images return completed inline `b64_json`, with `n=1`; unsupported fields are
rejected. Camera workflows accept yaw/elevation/distance. ESRGAN uses fixed 4x
scaling. See [the API runbook](../deploy/llama-swap/README.md#api) for exact fields.

Pinned v266 does not dispatch `/v1/videos` by body model name; the two existing
upstream passthrough URLs select the video services. Include the canonical
workflow ID in `model`. Videos return synchronous inline MP4 plus dimensions,
frames/fps and media type. This is a custom media extension, not asynchronous
OpenAI Video Jobs. The old MCP containers remain stopped, but both original MCP
URLs are now served by the thin adapter using the existing secret and LAN rules.
Its six legacy tools and new `run_workflow` call the current HTTP image/video APIs;
no client connection reconfiguration is required. The MCP secret is separate from
the llama-swap API key. See [MCP compatibility and validation](MCP-ADAPTER.md).

GPU monitoring uses the already installed
`/opt/rocm/core-10.0/bin/rocm-smi`, exposed through the system unit PATH. YAML
`performance.disabled: false` and `performance.every: 5s` control polling. No
LACT, Prometheus server or extra monitoring daemon was introduced. R9700 GPU
utilization, VRAM, temperature, fan and power were verified. These are whole-GPU
readings, not per-workflow or KV attribution; allocator reservations can count as
used VRAM even between requests.

## Local versus Mac encoding, and LTX status

The existing tunnel maps local loopback ports to the same ports on the Mac:

| Port | Encoder use in current workflows |
| --- | --- |
| 8199 | Qwen Image 2.1 generation/editing |
| 8200 | Flux2 Klein |
| 8201 | Krea2 Q4 / Kroma 0.3.1 |
| 8202 | Moss SFT |

Remote services exchange metadata and safetensors through the existing binary
protocol. Diffusion and VAE decoding remain local on the R9700. Z-Image uses a
local CPU text encoder; the other local variants use the encoder locations in
the catalog above. Selecting an API URL does not change encoder placement.

Both LTX encoders remain **local**. The requested Mac migration is explicitly
paused and must not resume automatically. Discovery found about 7.8 GiB free on
the Mac's shared disk, versus roughly 20 GiB for the matching checkpoints, and a
small INT8 ConvRot test hit unsupported MPS `aten::_int_mm`. Storage, compatible
inference and conditioning-tensor validation are pending. Resume details are in
[the paused migration note](PYTORCH-WORKFLOWS.md#paused-move-both-ltx-encoders-to-the-mac).

LTX's local runtime now releases the optional prompt generator before loading
the main text encoder, and separates encoding, diffusion and decoding residency.
An audit also restored the DynamicVRAM/Aimdo initialization that direct node
imports had omitted. Both LTX profiles select this with
`worker.comfy_memory_management: true`. Other workflows retain their previously
validated memory behavior.

Earlier default video GPU checks passed, but those predate the latest LTX memory
startup correction. Its CPU regressions pass; GPU confirmation of the corrected
paths remains pending. The optional expansion repeat was rejected by automatic
approval review after a host OOM incident and has not been rerun. That incident
caused one automatic router restart under the old `OOMPolicy=stop`; containment
was subsequently changed. Later router restarts for deployment/monitoring were
explicitly authorized and performed while idle.

## Service ownership and applying changes

`llama-swap.service` is enabled and active. `radiance-mcp.service` is also enabled
and active; it owns only the CPU HTTP adapter on 4206/4209 and depends on the
router without owning or restarting its inference children. Its descendants are its model
services; loopback ports are assigned dynamically from 18500, so clients should
use the public router rather than pinning a private backend port.

The standalone units `comfyui.service`, `radiance-swift.service`,
`radiance-swift-abliterated.service`, `lucebox.service`,
`vllm-swift-gguf.service` and `vllm-swift-int4.service` are disabled and inactive.
The router unit conflicts with legacy inference units. Containers `comfy-mcp`,
`comfy-mcp-proxy`, `comfy-simplegen-v046` and `comfy-simplegen-concurrent` are
stopped with explicit restart policy `no`. Their data and model files remain
available for deliberate rollback. GPU render-device setup and the Mac tunnel
remain dependencies of the active router.

| Change | Where to edit | Takes effect |
| --- | --- | --- |
| IDs/aliases, residency sets, API keys, polling | `deploy/llama-swap/config.yaml` | Planned router config reload; automatic watching is off |
| LLM weights/context/headroom/queue/reasoning | `profiles/radiance-swift.json` | Next Radiance process load; replacing it loses resident KV |
| Media deployment paths/queues/deadlines/memory startup | Matching `profiles/pytorch-*.json` | Next service load; existing processes retain old settings |
| Workflow composition/model-specific operations | `inference_service/workflows/` or `models/` | Next worker load; current workers retain imported code |
| Router unit / telemetry executable PATH | Repository unit, then install to `/etc/systemd/system/` | systemd daemon reload, then planned router restart |
| MCP listeners, credential source, uploads/job settings and workflow aliases | `deploy/mcp/config.json` / `mcp_adapter/` | Next adapter start; restarting it does not restart the router but can interrupt outstanding MCP media requests |
| Mac address/forwarded ports | Installed tunnel unit | Daemon reload and planned tunnel restart; in-flight encoder calls can fail |

v266 SIGHUP reload can retire backend processes even if the router PID remains
unchanged. Treat reload as potentially cache-losing, arrange idle work first,
and do not use it merely to refresh this documentation. `daemon-reload` alone
neither restarts processes nor applies new model/cache settings. Never use the
legacy `inference-switch`, image wrapper or standalone launchers as routine
controls while llama-swap owns the stack.

## Read-only inspection and further references

Use the app for authenticated model state, load/unload controls and performance.
Useful host commands that do not load models:

```sh
systemctl status llama-swap.service --no-pager
systemctl cat llama-swap.service qwen-mac-encoder-tunnel.service
systemctl is-enabled comfyui.service radiance-swift.service lucebox.service
podman ps -a --format '{{.Names}}\t{{.Status}}'
build/llama-swap/llama-swap -config deploy/llama-swap/config.yaml -validate
```

Authenticated `GET /running`, `/v1/models` and `/api/performance` do not require
starting a model. Only inspect `/upstream/radiance-swift/server_info` or
`/upstream/radiance-swift/sessions` when Radiance is already resident: upstream
requests can otherwise trigger a model load and residency changes.

- [MCP adapter, unchanged client endpoints and credentials](MCP-ADAPTER.md)
- [Operator/API runbook](../deploy/llama-swap/README.md)
- [Python workflows, inventory and paused LTX work](PYTORCH-WORKFLOWS.md)
- [Allowed coexistence sets and measured limits](COEXISTENCE.md)
- [Migration decisions and implementation history](LLAMA-SWAP-INTEGRATION.md)
- [Durable workflow validation summary](pytorch-workflows-validation.json)
- [Archived pre-migration deployment](ROUTING-AND-CONFIG-LEGACY.md)
