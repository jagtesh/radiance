# Inference routing and configuration

Current operating guide for `/opt/radiance` on LinuxMacan, checked **2026-10-26
(UTC)** against repository configuration and the running services.
llama-swap is the public entry point and inference lifecycle owner. The earlier
Lucebox/shared-ComfyUI deployment is retained in
[the legacy reference](ROUTING-AND-CONFIG-LEGACY.md), not used by this stack.

## Image headroom change (2026-11-01)

The operator requested a 150,000-token LLM cap and transfer of the freed KV VRAM
into image headroom. Both active Swift-with-critic and AMD Qwen profiles now set
`--max-model-len 150000 --gpu-headroom-mib 9776` (about 9.55 GiB).
The non-critic Swift fallback uses 150000 / 9648 MiB, preserving its original
128 MiB headroom difference. Glimmer remains at its smaller native 131072 context
and exclusive routing; this change does not extend its context or migrate it
into the image coexistence matrix.

The increase is 3504 MiB per profile: the observed Qwen-family FP8 attention KV
cost is 32768 bytes/token; reducing 262144 to 150000 frees 3504.5 MiB. The half MiB
rounding margin and existing critic/recurrent/draft reservations remain available
to the engine. This is a budget calculation, not a new measured coexistence pass.

Staged only: no backend restart, unload, router reload, or KV discard was performed.
The resident Swift process still has its old 262144-token allocation until its
next ordinary backend load. Verify `/server_info` context and KV capacity and
actual GPU headroom after that load before reporting the new allocation as live.
The kernel OOM kills for exclusive Krea2 Edit on 2026-11-01 remain unresolved;
extra shared-image VRAM alone does not establish a host-memory fix.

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
| LLM context | Swift / AMD Qwen configured for 150000 on next load; Glimmer remains 131072; FP8 KV |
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
| `kreation` | `krea2`, `comfy-krea2` | Krea2 MXFP4, three-LoRA sequence; Mac encoder/VAE |
| `kreation-full` | — | Krea2 MXFP4, original full-resolution defaults; Mac encoder/VAE |
| `qwen-image` | `comfy-qwen-image` | Qwen Image 2.1 MXFP4 generation; Mac encoder/VAE |
| `qwen-edit` | `comfy-qwen-edit` | Qwen Image 2.1 MXFP4 editing; Mac encoder/VAE |
| `flux2` | `flux2-klein-4b`, `comfy-flux2` | Flux2 Klein Q4; Mac encoder |
| `kroma-031` | `comfy-kroma` | Kroma 0.3.1 MXFP4; Mac encoder/VAE |
| `kroma` | — | Original Kroma 0.3; local CPU encoder |
| `kroma-enhance` | — | Kroma source-image enhancement; local CPU encoder |
| `moss` | `moss-image-sft`, `comfy-moss` | Moss SFT INT8, single-layer guidance; Mac encoder |
| `z-image` | `z-image-turbo`, `zimage` | Z-Image Turbo INT8; local CPU Qwen3 encoder |
| `krea2-edit` | — | Krea2 MXFP4 identity editing; Mac Pro encoder and VAE |
| `krea2-anygles` | — | Krea2 camera control with MoGe/SAM; local encoder |
| `krea2-anygles-loras` | — | Camera control with alternate LoRA stack; local encoder |
| `firered-edit` | — | FireRed 1.1 Lightning editing; local encoder |
| `esrgan-upscale` | — | Alpha-preserving 4x ESRGAN; no text encoder |
| `spaceship` | — | Krea2 MXFP4 generation, optional Darkbrush; Mac encoder/VAE |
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
| Radiance plus light image | `radiance-swift` + one of `qwen-image`, `qwen-edit`, `kreation`, `krea2-edit`, `moss`, `z-image` |
| Light images without Radiance | Any subset of `moss`, `z-image`, plus either `kreation` or `krea2-edit`, plus either `qwen-image` or `qwen-edit` |
| Glimmer LLM | `radiance-glimmer` alone; selecting it evicts all other backends |
| Other image/video workflows | One backend alone; other backends are evicted |

Qwen generation/editing are alternatives because separate services duplicate the
same model weights. Flux2 and Kroma 0.3.1 use Mac encoders but remain outside the
current light-model allowlist. Encoder location alone does not determine policy. Krea edit now joins the light group after its diffusion migration to MXFP4 and Mac-only conditioning/VAE placement. The 2026-11-01 matrix transition test and a real default-target 840x1256, ten-step Krea edit passed with Swift resident and healthy. Krea conditioning uses Mac MLX Q4 and its VAE uses Mac MPS FP16. Anygles remains exclusive because its local encoder/SAM path is unmigrated.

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
| 8201 | Krea2 / Kroma 0.3.1 |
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

### Python workflow RAM admission

Set `worker.minimum_available_ram_gib` in each `profiles/pytorch-*.json` to a
measured minimum available system RAM budget (GiB), including loading peaks and
working headroom. Omitted or zero disables this check. No per-model measurements
are assumed. The service checks Linux `MemAvailable` and cgroup v2 limits before
spawning its tensor worker. Insufficient RAM returns HTTP 503 `insufficient_memory`
with the model, required RAM, available RAM, and corrective action. No worker or
model is loaded. A later request checks again and can load once memory is freed.
The lightweight API health endpoint returns HTTP 200 with `ready: false` and
`status: insufficient_memory` so llama-swap can forward the actionable refusal.
This is a snapshot admission check, not a reservation or a guarantee against
later RAM exhaustion; it does not measure GPU VRAM or generation-size peaks.
Changes take effect on the next normal service load; no restart is required here.
SIGKILL errors identify forced termination and possible memory exhaustion without
claiming that OOM was confirmed.

### Krea2 Edit auxiliary placement

`pytorch-krea2-edit.json` now configures `worker.mac_auxiliary`: the existing
port-8201 Mac Pro Qwen3-VL encoder receives the image-grounded edit template;
VAE encode/decode uses a checksum-verified, execution-scoped SSH worker on Mac Pro.
Only diffusion weights load on R9700. Existing Mac encoder services are reused,
not restarted. This source/profile change applies on the next ordinary backend
load; no active process was restarted. Saved GUI workflows and other API profiles
are separate consumers and are not migrated by this edit-workflow change.

### Krea2 MXFP4 migration (2026-11-01)

All current Krea diffusion consumers now select the private Quark MXFP4 loader,
including former FP8 presets and saved GUI subgraphs. Q4 was deleted by user
authorization; no fallback/download restores it. Loader source/install and the
precise consumer receipt are recorded in `/code/ComfyUI/docs/local/model-storage.md`.

llama-swap and radiance-mcp were restarted with explicit authorization. Krea2 Edit
passed an actual 512px eight-step API edit after restart, with Mac conditioning
and Mac CPU VAE. Kreation/full/Spaceship also use Mac auxiliaries. Optional
Spaceship prompt expansion returns 503 until a Mac LLM endpoint is configured.
Anygles conditioning/SAM geometry and saved GUI auxiliary placement remain
unmigrated and must not execute locally while another inference service runs.
Their weight selection is migrated; camera and all LoRA-stack compatibility
are not claimed from the identity-edit validation.

Qwen Image 2.1 MXFP4 was converted and passed isolated generation/edit tests;
production Qwen stays on its existing UC Q4 source. See the separate experiment
report; the new official-base quantization is not the same source as that UC model.

### Qwen MXFP4 and removal of local auxiliary weights

User authorized replacing all current Qwen Image 2.1 diffusion consumers with
MXFP4, then deleting local auxiliary weights once Mac replacements were verified.
`qwen-image`/`qwen-edit` use the private loader and `worker.mac_auxiliary` VAE
configuration; saved GUI graphs use `QuarkMXFP4Loader` and `MacVAELoader`.
Mac MPS encoder remains on8199 and the SSH Mac CPU VAE verifies its checksum.
The former local-only routes stay disabled, without local weight dependencies.

The Q4 diffusion, local INT8 Qwen3-VL8B encoder and local Qwen2.1 VAE were deleted
after checksum/consumer checks and a real Mac tiled encode/decode and fresh encode
passed. Do not restore them from historical setup receipts. See the authoritative
ComfyUI model inventory and `experiments/qwen21_mxfp4/results/removal-receipt.json`.
The source switches from a UC fine-tune to the converted official BF16 base; this
is explicitly user-authorized deployment, not a same-source quality-parity claim.

Production generation passed after removal with Radiance co-resident. This change
requires no global service restart: nonresident Qwen backends load the updated
source/profile on request. Mac encoder and router/LLM services were preserved.

### Kroma MXFP4 migration and memory policy

All current Kroma 0.3 and 0.3.1 diffusion consumers now select their respective
private Quark MXFP4 checkpoints. Version choices are preserved. The three API
profiles and eight current GUI/API graph files migrated; five Kroma GUI graphs
now use the Mac conditioning encoder and VAE. Original 0.3 BF16, 0.3.1 Q4 and
the now-unused local BF16 conditioning encoder were deleted after publisher
checksum, consumer and real workflow checks. Krea's old FP8 diffusion file was
also deleted under the explicit all-converted-originals instruction.

Production profiles use `--novram`, 3GiB reserve, `worker.max_torch_vram_gib: 2.5`
and `worker.minimum_available_ram_gib: 11`. The Torch cap is enforced by the
existing bootstrap; the available-RAM floor rejects before worker spawn and is
a snapshot check, not a memory reservation or arbitrary-resolution guarantee.
Other profiles retain their behavior when the optional cap is unset.

Six separate 512px generation/enhancement/identity-LoRA runs passed; both variants
applied all 256 identity LoRA patch keys. Peak allocated/reserved GPU usage was
1.34/2.04GiB, maximum local RSS 10.38GiB. The three actual production workflow
classes/profile settings also passed separate direct-invocation tests, including
Mac tiled VAE decode. These are not public-router or 1024px validation claims.
Existing router exclusivity rules remain. The initial higher-residency SIGKILL
run is excluded; cause was not confirmed. See `/code/ComfyUI/experiments/kroma_mxfp4/README.md`
and the authoritative ComfyUI model inventory for exact artifacts and removals.
No router/LLM restart command was issued for this migration.

### Reusable Krea LoRA profiles

Named stacks live once in `deploy/llama-swap/lora-profiles/krea2.json`. Krea API
profiles reference that file with `worker.lora_profiles_file` and choose a
`worker.default_lora_profile`. All Krea workflows default to the model's `default` stack; Qwen and Kroma have
no LoRA registry or default and reject a Krea `lora_profile`. The primary stacks
are extracted from the connected model edges in these exact saved workflows:

| Profile | Source under `/code/ComfyUI/user/default/workflows/` | Ordered model-only LoRAs |
| --- | --- | --- |
| `default` | `Krea2-Identity-Edit-INT8.json` | `PornKrea2_epoch_10.safetensors` 1.3 → `krea2_identity_edit_v1_2.safetensors` 1.0 → `realism_engine_krea2_v3.1.safetensors` 0.8 |
| `skye` | `Kreation.json` | `RLY-thot_shot-KREA2-skye-v1-trigger-rlyskye.safetensors` 0.8 → `PornKrea2_epoch_10.safetensors` 0.8 → `realism_engine_krea2_v3.1.safetensors` 1.2 |

`skye` uses `Kreation.json`, not `Kreation-v1.json` or another variant. Node/link
order, enabled state and unlinked strength/name widgets were checked. The registry
also retains explicit `base`, `anygles`, and `darkbrush` choices.

To add a character, add a named array to that shared JSON object, for example:

```json
"my_character": [
  {"filename": "characters/my_character.safetensors", "strength": 0.8}
]
```

This is an example entry, not an installed character model. Filenames resolve
through ComfyUI's normal LoRA folders; only the profile name comes from a request.
Use the character's trigger text in the prompt when its LoRA requires it. An empty
array selects the base model. Values are ordered model-only patches; encoders are
not patched. No additional weights are downloaded or duplicated.

MCP `generate_image`, `edit_image`, and `run_workflow` accept `lora_profile`:

```json
{"model": "krea2", "prompt": "a portrait", "lora_profile": "skye"}
```

The same name works in `edit_image` with an `image` argument. Omit `lora_profile`
to use that workflow's default; `list_capabilities` lists names and defaults per
workflow. Unsupported workflows and unknown names fail before inference is queued.
The selected name is included in MCP results, request records and retry identity.
Changing the name requires a new `request_id`.

Krea Edit supplies `worker.required_loras` only when the selected stack does not
already include that filename. Thus `default` preserves identity-edit in the middle
exactly once; `skye` receives the required identity-edit patch before its own stack.
Switching profiles starts from the unpatched base;
patches from earlier requests do not accumulate. Only the current optional stack
is retained, rather than preloading every profile. Anygles reapplies its separate
projection/control adapter after a stack switch. Its existing local-conditioning
qualification limits remain unchanged.

Spaceship also defaults to `default`; `darkbrush=true` selects `darkbrush` unless an
explicit `lora_profile` is supplied. An explicit name takes precedence; define a
combined stack if both a character and that style are wanted.

MCP 1.1.1 advertises these model-scoped defaults and named selections. Configuration is read at process startup: the MCP
adapter and affected inference workers need to load the new code/configuration
before use, and later registry edits need those processes reloaded. This change
does not restart active services. Saved GUI workflow LoRA nodes are independent.

Validation: 32 inference tests and 11 real-protocol MCP tests passed using fake
inference, including stack switching, required edit patches, control-adapter
ordering, JSON/multipart forwarding, defaults, name refusal and retry identity.
No GPU image-quality, memory or speed result is claimed for new combinations.

### Authorized LoRA-profile reload and live checks (2026-11-02)

At the user's explicit request, `llama-swap.service` and `radiance-mcp.service`
were restarted at 00:11:11 UTC. New main PIDs: 2526305 and 2526306 respectively.
This clears earlier inference children; backends reload the new configuration
on demand. The Mac encoder tunnel remained active, all four Mac encoder health
endpoints returned 200, and the unused ComfyUI GUI service remained inactive.
Both MCP listeners returned healthy status and retained the Basic-auth 401 gate.
An authenticated live MCP version/schema check remains pending because the saved
client credential was unavailable; its file path was requested. Protocol tests
previously verified the 1.1.1 schema using test credentials.

Five actual router API image requests passed at 512x512, four steps, seed 42:
generation `default → skye → default`, then editing with `default` and `skye`.
The repeated default PNGs are byte-identical. Both edits changed the blue shirt
to green and broadly retained the synthetic portrait. The final edit worker was
healthy and idle. These tests had no co-resident LLM; they do not establish broad
image-quality, default-resolution, or performance qualification. Receipts and
images: `/code/ComfyUI/experiments/krea2_mxfp4/results/lora-profiles-live/`.
