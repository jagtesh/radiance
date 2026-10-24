# Inference routing and configuration — legacy deployment

> Archived pre-migration reference. Current operation is documented in
> [Inference routing and configuration](ROUTING-AND-CONFIG.md). The installed-unit
> inventory below describes the pre-migration setup; those inference units and
> image containers are stopped during cutover. Do not execute the legacy switch
> commands while llama-swap is active; their service starts conflict with it.

This is the host-specific operating guide for Radiance, the Lucebox request
router, and ComfyUI image generation on the shared 32 GiB GPU. Paths and saved
settings were checked on 2026-10-24. They describe configuration on disk;
an already running process may still use settings from its previous start.

There are three independent choices: which LLM backend handles requests,
which services share the GPU, and which image workflow profile the client uses.
There is currently no single command or configuration file that selects all three.

## Mode selection and settings at a glance

| Intended mode | GPU services | Image endpoint | LLM settings | What changes automatically |
|---|---|---|---|---|
| Exclusive ComfyUI | ComfyUI; managed Radiance/Lucebox stopped | Full profile, port 4206 | LLM stopped; no cache retained in that process | `inference-switch comfy` changes service ownership only |
| Exclusive Radiance | Radiance; ComfyUI/Lucebox stopped | None needed | Whatever the selected launch path supplies; headroom is not automatically reduced | `inference-switch radiance` starts the installed service |
| Exclusive Lucebox | Lucebox and its selected backend; ComfyUI/Radiance stopped | None needed | `/opt/lucebox/models.json` | `inference-switch lucebox` starts the installed router service |
| Concurrent Radiance and images | Radiance and ComfyUI | Concurrent profile, port 4209 | Previously validated with 11264 MiB headroom, one sequence, context 114688 | Nothing selects this mode as a whole; service state, LLM budget, and image endpoint are separate |

The full image endpoint can be called without first selecting exclusive mode;
it does not enforce exclusive ownership. Likewise, choosing the concurrent
endpoint does not reserve memory or guarantee that its workflow fits.

## Repository launchers versus installed services

These are distinct launch paths, with different saved settings as of the date
above. The discrepancy must be resolved deliberately during deployment.

| Launch path | Settings actually read on its next start | Saved context / headroom / sequence count | Port |
|---|---|---|---|
| `./start.sh` in `/opt/radiance` | `scripts/serve-swift-abliterated.sh`, then `deploy/swift-abliterated.conf` | Model default (`0`, currently 262144) / 6144 MiB / 1 | 8000, bound to all interfaces |
| `scripts/serve-swift-abliterated.sh` directly | Same repository configuration | Model default / 6144 MiB / 1 | 8000, loopback by default |
| Installed `radiance-swift.service` | `/etc/systemd/system/radiance-swift.service` overridden by `/etc/systemd/system/radiance-swift.service.d/qwen-headroom.conf` | **114688 / 11264 MiB / 1**, hardcoded in the installed override | 8000, all interfaces |
| Installed `radiance-swift-abliterated.service` | Repository launcher and its config | Model default / 6144 MiB / 1 | 8001, all interfaces |
| Repository `deploy/radiance-swift.service` and its repository override | Templates call the repository launcher | Model default / 6144 MiB / 1, if these templates are installed | 8000, all interfaces |

The installed Swift base unit itself names context 262144 and eight sequences,
but the installed `qwen-headroom.conf` clears and replaces its entire `ExecStart`.
The override wins. Editing the base unit alone therefore does not change the
effective command. Editing the repository `.conf` currently does not change the
installed hardcoded Swift service either.

`inference-switch radiance` uses **installed `radiance-swift.service`**, not
`./start.sh` and not `radiance-swift-abliterated.service`. The alternate service
on 8001 is outside the switcher's managed list and can still consume GPU memory.
Do not start both Radiance services accidentally.

To make the primary installed service use the repository configuration during a
planned deployment, replace the effective override with the launcher-based
command. Installing both templates below also reconciles the base unit; replacing
the base is not required when the override replaces its entire command. These
commands change installed units but do not restart the server:

```sh
sudo install -m 0644 /opt/radiance/deploy/radiance-swift.service \
  /etc/systemd/system/radiance-swift.service
sudo install -d /etc/systemd/system/radiance-swift.service.d
sudo install -m 0644 /opt/radiance/deploy/radiance-swift.service.d/qwen-headroom.conf \
  /etc/systemd/system/radiance-swift.service.d/qwen-headroom.conf
sudo systemctl daemon-reload
systemctl show radiance-swift.service -p ExecStart
```

Installing those templates makes the **next start** use the newer 6144 MiB
headroom configuration. It does not change the running cache. Choose the intended
budget before the next start; the newer budget is not validated for concurrent
images. Starting via `start.sh` while a service already owns the same port or
GPU is not a deployment procedure.

## GPU memory reservation locations

| Setting and exact location | Saved value | Meaning |
|---|---|---|
| `GPU_HEADROOM_MIB` in `/opt/radiance/deploy/swift-abliterated.conf` | 6144 MiB = 6 GiB | GPU memory Radiance leaves unclaimed; read by the repository launcher |
| `--gpu-headroom-mib` in `/etc/systemd/system/radiance-swift.service.d/qwen-headroom.conf` | 11264 MiB = 11 GiB | Same GPU budgeting concept, but hardcoded in the currently installed primary service |
| `--max-model-len`, `--max-num-seqs`, and `--kv-cache-dtype` in the effective Radiance launch command | Depends on launch path above; FP8 in both | Determines worst-case cache demand alongside model layout |
| ComfyUI command in `/etc/systemd/system/comfyui.service.d/zz-workflow-models.conf` | No fixed `--reserve-vram` value in the inspected command | Uses ComfyUI's memory management; there is no matching fixed 6/11 GiB allocation for it |
| Lucebox `memory.reserve_bytes` in `/opt/lucebox/models.json` | 2147483648 bytes = 2 GiB | **Host-RAM** accounting reserve, passed as `LUCEBOX_RAM_RESERVE_BYTES`; not GPU headroom |
| Concurrent API container `--memory 512m` in `/opt/comfyui-simplegen/concurrent/deploy/start.sh` | 512 MiB | Host memory cap for the lightweight API container; does not cap the separate ComfyUI engine's VRAM |

Radiance headroom is a budgeting allowance, not a GPU partition or a reservation
granted to ComfyUI. It leaves capacity unused by Radiance's planned allocations;
other processes and driver allocations can consume it. There is no hard VRAM
isolation between these services. Peak image memory must fit alongside the
running LLM, its active cache, and other GPU allocations.

Reducing headroom from 11264 to 6144 MiB gives Radiance up to 5120 MiB more room,
subject to its actual demand and other fixed costs. It removes that allowance
from the space available for concurrent image work. The previous 11 GiB image
budget is therefore not preserved by the newer launcher configuration.

For the earlier concurrent budget, the equivalent repository config values are:

```sh
MAX_MODEL_LEN=114688
GPU_HEADROOM_MIB=11264
```

Those are historical operating values, not proof that every 114688-token request
fits: the recorded actual attention capacity was 114656 tokens, slightly below
the configured limit. Always compare the startup cache receipt with the intended
request length. The cache rounding fix in newer code addresses this class of
shortfall, but does not establish concurrent-workflow capacity by itself.

No dedicated stored LLM-only preset exists. The current repository values are
the expanded-context settings; they still leave 6 GiB headroom even if ComfyUI
is stopped. Reclaiming more of that space requires an explicit config change
and a later process start.

## Components and source locations

| Component | Source or configuration | Responsibility |
|---|---|---|
| Lucebox request router | `/opt/lucebox/model_router.py` | Model selection, aliases, admission queue, session metadata, streaming, timeouts, and backend lifecycle |
| Lucebox model settings | `/opt/lucebox/models.json` | Model definitions, default model, and serving limits |
| Lucebox service | `/etc/systemd/system/lucebox.service` | Runs the Python router on the host |
| Exclusive engine switch | `/usr/local/bin/inference-switch` | Stops competing services and starts ComfyUI, Radiance, or Lucebox |
| Radiance launcher | [`scripts/serve-swift-abliterated.sh`](../scripts/serve-swift-abliterated.sh) | Launches Swift with the shared configuration and optional CLI overrides |
| Radiance settings | [`deploy/swift-abliterated.conf`](../deploy/swift-abliterated.conf) | Context limit and GPU headroom |
| Radiance entry point | [`start.sh`](../start.sh) | Calls the Swift launcher, binding to all interfaces |
| Radiance service templates | [`deploy/radiance-swift.service`](../deploy/radiance-swift.service), [`deploy/radiance-swift.service.d/qwen-headroom.conf`](../deploy/radiance-swift.service.d/qwen-headroom.conf) | Repository service definitions that use the launcher |
| ComfyUI service and overrides | `/etc/systemd/system/comfyui.service`, `/etc/systemd/system/comfyui.service.d/` | Runs the shared ComfyUI engine on port 8188 |
| Full image API source | `/opt/comfyui-simplegen/source` | Full image workflow service and registration tools |
| Concurrent image API source | `/opt/comfyui-simplegen/concurrent` | Concurrent workflow service and registration tools |
| Concurrent workflow registry | `/opt/comfyui-simplegen/concurrent/deploy/profile/config.concurrent.json` | Workflow selection and public model definitions |
| Remote encoder nodes | `/code/ComfyUI/custom_nodes/qwen_remote_encoder/` | Calls the Mac text encoders from ComfyUI workflows |

The Lucebox router is separate from Radiance's direct HTTP server. Its saved
model list does not automatically become Radiance's model list. Likewise, the
image API services submit work to ComfyUI; they do not route LLM requests.

## Image profile endpoints

| Profile | Client MCP endpoint | Local API backend | Workflow registry in the mounted volume |
|---|---|---|---|
| Full | `http://192.168.2.191:4206/mcp` | `127.0.0.1:4208` | `config.json` |
| Concurrent | `http://192.168.2.191:4209/mcp` | `127.0.0.1:4210` | `config.concurrent.json` |

Both profiles submit to the same ComfyUI engine at `http://127.0.0.1:8188`.
The concurrent container is named `comfy-simplegen-concurrent`. Both endpoints
use the existing MCP Basic Authorization credential; credentials are not stored
in this guide.

The deployed registries and workflow files live under:

```text
/var/lib/containers/storage/volumes/comfy-simplegen-blueprints-v030/_data/
```

Change the MCP connection URL to select a profile. This selects its workflow
definitions; it does not start ComfyUI, stop an LLM, or change GPU memory limits.
ComfyUI executes one workflow at a time even when clients submit multiple jobs.

## LLM model definitions and router configuration

Radiance's Swift launcher selects:

```text
/opt/radiance/models/swift-abliterated/swift-1.5-abliterated-mxfp4-df2.rad
```

It serves the model as `swift-abliterated`, with tensor parallelism 1, FP8 KV,
one sequence, 2048 maximum batched tokens, and medium reasoning effort. The
context and headroom are the two fields in `deploy/swift-abliterated.conf`.
The model path, served name, batching, and other flags are still in
`scripts/serve-swift-abliterated.sh`; they have not all been moved into the config
file. CLI arguments appended to the launcher are parsed after its defaults.

Lucebox is a separate stack with these definitions in `/opt/lucebox/models.json`:

| Request model ID | Target weights | Draft weights |
|---|---|---|
| `qwen3.8-27b` | `/code/models/qwen38/Qwen3.8-27B-UD-IQ4_XS.gguf` | `/code/models/qwen38/qwen38-dflash2-q8_0.gguf` |
| `qwen3.8-27b-abliterated` | `/code/models/qwen38/Huihui-Qwen3.8-27B-abliterated-UD-IQ4_XS.gguf` | Same Qwen draft |
| `gemma-4-26b-a4b` | `/code/models/gemma4/gemma-4-26B-A4B-it-qat-UD-Q4_K_XL.gguf` | `/code/models/gemma4/gemma-4-26B-A4B-it-DFlash-q8_0.gguf` |
| `qwen3.8-27b-pflash` | Canonical alias of `qwen3.8-27b`; same weights | Same Qwen draft |
| `qwen3.8-27b-swift` | `/code/models/swift-qwen/ukisai_Swift-1.5-Qwen3.8-27b-IQ4_XS.gguf` | Same Qwen draft |

All five definitions specify context 131072 and concurrency 1. The default is
`qwen3.8-27b-swift`. The router listens on port 8216 and manages a backend on
loopback port 18216 using:

```text
/opt/lucebox/work/concurrency-20260913/alternating-candidate/dflash_server
```

The Qwen definitions use a draft block size of 16, hybrid cache `auto`, cache
default policy `auto`, compression score window 8192, and hybrid projections
disabled. Their extra arguments enable automatic prefill compression with a
0.2 keep ratio, `/code/models/qwen38/Qwen3-0.6B-BF16.gguf` as the prefill drafter,
`--prefill-skip-park`, and `/opt/lucebox/templates/swift-qwen.jinja` as the template.
These settings belong to Lucebox; they do not configure Radiance.

| Lucebox serving field | Saved value |
|---|---|
| `max_concurrency`, `max_queue` | 1 active request, up to 4 queued |
| `queue_timeout`, `load_timeout`, `body_timeout` | 120, 180, 15 seconds |
| `prefill_timeout`, `token_timeout`, `request_timeout` | 1800, 120, 3600 seconds |
| `cancel_grace`, `stop_grace` | 5 seconds each |
| `prefix_cache_slots` | 2 |
| `backend.prefix_cache_device` | `gpu` |

The `memory` object is host-memory accounting: `bytes_per_token=98304`,
`work_bytes_per_token=8192`, `fixed_bytes=1073741824`,
`reserve_bytes=2147483648`, and `snapshot_max_bytes=4294967296`.
The router translates those fields into the backend's RAM/snapshot environment
settings. Changing them is not a substitute for Radiance GPU headroom.

The installed Lucebox unit runs `/opt/lucebox-python/bin/python`; the repository
template `/opt/lucebox/deploy/lucebox.service` instead names a serving virtualenv,
a service user, and a separate log directory. As with Radiance, template edits
do not install themselves. The installed `concurrent-prefill.conf` override sets
mixed prefill chunks to 64 tokens and idle prefill chunks to 512 through backend
environment settings; it does not select the concurrent image profile.

## Image models and workflow configuration

The following inventory comes from the deployed registries and graph files,
rather than inferring model settings from endpoint names. Public model aliases
may differ from the internal blueprint IDs below; inspect the API's capability
listing when choosing a client model name.

### Full profile models

Graphs are under the deployed registry directory, currently revision
`7e39fa7a-18e3-4734-8f97-bb271afbc1c3/`.

| Blueprint ID / graph filename | Diffusion weights | Text encoder | VAE / defaults |
|---|---|---|---|
| `kreation` / `kreation.api.json` | `krea2_turbo_fp8_scaled.safetensors` | Local `qwen3vl_4b_fp8_scaled.safetensors`, device `default` | `qwen_image_vae.safetensors`; 1024×1024, 8 steps; three LoRAs retained in graph |
| `qwen-image` / `qwen-image.api.json` | `qwen-image-2.1-UC-Q4_0.gguf` | Remote Qwen encoder | `qwen_image_2.1_vae_bf16.safetensors`; tiled decode; 1 MP square selector, 25 steps |
| `kroma` / `kroma.api.json` | `kroma-v0.3-turbo.safetensors` | Local CPU `qwen3vl_4b_bf16.safetensors` | `qwen_image_vae.safetensors`; 1024×1024, 12 steps |
| `krea2-edit` / `krea2-edit.api.json` | `krea2_turbo_int8_convrot.safetensors` | Local `qwen3vl_4b_fp8_scaled.safetensors`, device `default` | `qwen_image_vae.safetensors`; 10 steps; identity-edit LoRA in graph |
| `qwen-edit` / `qwen-edit.api.json` | Same Qwen Q4 diffusion weights | Remote Qwen encoder | Same Qwen VAE; tiled decode; 25 steps; edit-image inputs |
| `ltx-text-video`, `ltx-image-video` / corresponding `.api.json` files | `ltx-2.5-22b-distilled-transformer-comfy-int8-convrot.safetensors` | Local `gemma4-12b-with-proj-ltx-2.5-comfy-int8-convrot.safetensors` and `gemma4_e2b_it_int8_convrot.safetensors` | Local `ltx-2.5-video-vae-conv-bf16.safetensors`, `ltx-2.5-audio-vae-bf16.safetensors`, and spatial upscaler |

### Concurrent profile models

Graphs are under `concurrent/` in the deployed registry directory and under
`/opt/comfyui-simplegen/concurrent/deploy/profile/concurrent/` in source.

| Blueprint ID / graph filename | Diffusion weights | Text encoder | VAE / defaults |
|---|---|---|---|
| `qwen-image` / `qwen-image.api.json` | `qwen-image-2.1-UC-Q4_0.gguf` | Remote Qwen encoder | `qwen_image_2.1_vae_bf16.safetensors`; local tiled decode, 25 steps |
| `qwen-edit` / `qwen-edit.api.json` | Same Qwen diffusion weights | Remote Qwen encoder | Same local tiled VAE; 25 steps; edit inputs |
| `flux2-klein-4b` / `flux2-klein-4b.api.json` | `flux-2-klein-4b-Q4_K_M.gguf` | Mac `flux2` encoder | Local `flux2-vae.safetensors`; 1024×1024, 4 steps |
| `kreation` / `kreation.api.json` | `Krea-2-Turbo-Q4_K_M-4.93bpw.gguf` | Mac `krea2` encoder | Local `qwen_image_vae.safetensors`; 768×768, 8 steps; original three LoRAs |
| `kroma-031` / `kroma-0.3.1.api.json` | `kroma-v0.3.1-turbo-opd-Q4_K_M.gguf` | Mac `krea2` encoder | Local `qwen_image_vae.safetensors`; 1024×1024, 8 steps |
| `moss-image-sft` / `moss-image-sft.api.json` | `moss_image_sft_int8_convrot.safetensors` | Mac `moss` encoder | Local `moss_image_vae_bf16.safetensors`; 1024×1024, 30 steps |

There are no video blueprints in the concurrent registry. The changes from the
full profile include model quantization, encoder location, resolution, and model
availability; the concurrent profile is not just the full API on another port.

Model filenames are resolved by ComfyUI loaders. Default model folders are
`/code/ComfyUI/models/diffusion_models/` or `models/unet/`,
`models/text_encoders/` or `models/clip/`, `models/vae/`, and `models/loras/`.
Configured extra model paths or symlinks can change the underlying storage
location; the workflow filename is the loader's selection, not necessarily an
absolute storage path.

### Source configuration versus deployed snapshots

For the full profile, `/opt/comfyui-simplegen/source/deploy/blueprints.json`
selects source workflows in `/code/ComfyUI/user/default/workflows/` and identifies
prompt, seed, size, step, and output nodes. Its
`scripts/register_blueprints.py` converts those UI workflows into versioned API
graphs, validates them, and publishes a registry into the shared volume.

For the concurrent profile,
`/opt/comfyui-simplegen/concurrent/deploy/profile/config.concurrent.json` maps
blueprints to the checked-in API graphs. Its `deploy/register_profile.py`
validates and copies those graphs and the registry to the shared volume.

Editing a source workflow or source registry does not automatically update its
deployed graph. Editing a deployed graph is also not a durable source change.
The API loads its registry when the app is created, so plan to recreate or
restart the affected image API process after publishing a changed registry.
That API process is separate from the ComfyUI engine and the LLM process.

The concurrent `deploy/start.sh` creates a container; it is not an idempotent
profile toggle and fails if that container name already exists. The full
`deploy/stage.sh` builds and stages a release, registers workflows, and creates
a container; it is not a simple exclusive/concurrent switch either. Do not run
either deployment script merely to choose which existing endpoint to use.

### ComfyUI service precedence and proxy configuration

The installed ComfyUI base unit runs `main.py` in `/code/ComfyUI`. Drop-ins are
applied by name; each `ExecStart=` reset replaces the previous command. The
inspected effective command from `zz-workflow-models.conf` is:

```sh
/code/ComfyUI/.venv/bin/python main.py --listen 0.0.0.0 --port 8188 \
  --use-ck-attention --fast-disk --disable-pinned-memory --workflow-models
```

`qwen-image.conf` selects CK attention, `z-ltx25-memory.conf` adds disk and pinned
memory settings, and `zz-workflow-models.conf` includes those flags plus workflow
models. `zzz-qwen-remote-encoder.conf` adds the tunnel dependency; it does not
change the command or workflow nodes. Both API profiles share this one engine.

The concurrent proxy setup is in
`/opt/comfyui-simplegen/concurrent/deploy/proxy.py`. It copies the Caddy `comfy`
server configuration, creates a listener on 4209, and forwards its image API
backend to 4210 instead of 4208. It writes through Caddy's local admin API on
2019 and saves a backup. It mutates proxy configuration; do not run it as a
read-only check or a routine profile switch.

## Where encoding and decoding run

For the deployed Qwen image-generation and editing workflows, both full and
concurrent profiles currently use the same division of work:

| Stage | Location | Workflow implementation |
|---|---|---|
| Text encoding | Remote Mac | `TextEncodeQwenImage21Remote` |
| Diffusion sampling | Local ComfyUI GPU | Local diffusion model and sampler |
| VAE decoding | Local ComfyUI | `VAELoader` and `VAEDecodeTiled` |

The full profile does **not** currently imply local text encoding. The
concurrent profile does **not** imply remote VAE decoding. These choices are
made by each workflow graph, rather than by the endpoint name or engine switch.
Other image models can use different nodes; inspect their registered graphs.

`qwen-mac-encoder-tunnel.service` forwards local ports 8199–8202 to the Mac at
`192.168.2.249`. Qwen uses 8199; the generic remote text node selects 8200 for
Flux2, 8201 for Krea2, and 8202 for Moss. The ComfyUI service has a dependency
override for this tunnel. Switching to exclusive ComfyUI does not replace remote
encoder nodes with local ones.

## Switching GPU ownership

The following commands change running services. They are operating instructions,
not commands executed when this document was created.

### Exclusive ComfyUI

```sh
sudo inference-switch comfy
```

The script stops `radiance-swift.service` and `lucebox.service`, starts
`comfyui.service`, and waits for `/system_stats` on port 8188. It takes a shared
lock, sleeps five seconds to allow GPU allocation release (without verifying
that allocations were released), and attempts to restore the previous
engine if startup fails. It also handles a recognized manually launched ComfyUI
when switching to ComfyUI.

Use the full MCP endpoint on port 4206 for the full workflow profile. The
concurrent endpoint can still select its smaller workflows with exclusive GPU
ownership; endpoint selection and service ownership are independent.

Stopping an LLM process loses its in-memory KV cache. This switch is not a
request-pause or cache-preserving handoff, and the script does not drain active
inference requests before stopping services.

### Exclusive LLM

```sh
sudo inference-switch radiance
# Or, for the Lucebox router and its configured backends:
sudo inference-switch lucebox
```

These stop the other services in the switcher's list. Radiance readiness is
checked at `127.0.0.1:8000/health`; Lucebox is checked at
`127.0.0.1:8216/livez`. That Lucebox check proves router liveness only;
`/readyz` or `/health` checks backend readiness. Radiance keeps its configured headroom even when ComfyUI
is stopped; exclusive ownership does not automatically give it more cache.

The switcher's service list is limited to ComfyUI, Radiance Swift, and Lucebox.
It is not a general detector or controller for every GPU process or alternate
Radiance service.

### Concurrent LLM and ComfyUI

There is no `inference-switch concurrent` command. Concurrent operation requires
both services to be running with a memory budget that leaves enough space for
the chosen image workflow, plus the concurrent MCP endpoint on port 4209.
Do not use `inference-switch` to enter concurrent mode: it stops the other engines.

The previous concurrent deployment was validated with one Radiance sequence,
a context setting of 114688, approximately 3.81 GiB of total KV pool, and
11264 MiB of GPU headroom. Its deployment record is:

```text
/code/ComfyUI/user/default/model-setup/concurrent-profile/deployment.json
```

The newer 262144-token context and 6144 MiB headroom settings have not inherited
that concurrent validation. Before enabling both services under those settings,
validate peak memory with the intended image workflows and LLM context length.
Image models, resolutions, and edit paths have different memory requirements.

### Concurrent mode runbook

1. Pause new work and check the running services, GPU users, and effective
   Radiance command. Check the alternate Radiance service on 8001 as well.
2. Select the memory budget in the file actually used by that launch path.
   The installed hardcoded primary service currently selects the historical
   concurrent budget; a launcher-based service reads `GPU_HEADROOM_MIB` and
   `MAX_MODEL_LEN` from the repository config. Do not assume they agree.
3. If a running LLM needs different settings, schedule its process restart
   separately: a client pause does not preserve its cache. Do not restart merely
   because the image endpoint is changing. If the existing process already has
   the intended settings, it can remain running.
4. With no competing Lucebox/alternate Radiance process, and only after the
   memory budget is suitable, start the missing services directly:

   ```sh
   sudo systemctl start radiance-swift.service
   sudo systemctl start comfyui.service
   ```

   `start` leaves an already active unit running; it does not apply newly edited
   settings to that process. Do not substitute `restart` without planning for
   cache loss and interruption.
5. Check `http://127.0.0.1:8000/health` and
   `http://127.0.0.1:8188/system_stats`. Confirm the existing concurrent image
   API container is running. If it already exists but is stopped, its lifecycle
   is controlled with `podman start comfy-simplegen-concurrent`, rather than
   creating another container with `deploy/start.sh`.
6. Select `http://192.168.2.191:4209/mcp` in the client. Test the intended
   workflow alongside a representative LLM request and context length. Healthy
   endpoints alone do not prove sufficient peak GPU memory.

To return to exclusive mode, finish or cancel active work first and use the
appropriate `inference-switch` command above. It terminates the other managed
engines. Changing from the concurrent image endpoint to the full endpoint alone
does not free the GPU or stop Radiance.

## What to edit and when it takes effect

| Requested change | Edit location | Application boundary |
|---|---|---|
| Radiance context or GPU headroom through launcher | `/opt/radiance/deploy/swift-abliterated.conf` | Next launcher-based Radiance start |
| Radiance context or GPU headroom through current installed primary service | `/etc/systemd/system/radiance-swift.service.d/qwen-headroom.conf`, or install launcher-based templates | `daemon-reload`, then a separately planned service start/restart |
| Radiance target model, batching, sequence count, or served name | Repository launcher, unless installed service still hardcodes its own command | Next process start using the edited command |
| Lucebox model selection, weights, context, queue, or timeout | `/opt/lucebox/models.json` | Next router start; no config hot-reload is defined in this router |
| ComfyUI engine flags or service dependencies | Effective file under `/etc/systemd/system/comfyui.service.d/` | `daemon-reload`, then a separately planned ComfyUI start/restart |
| Image model weights, encoder location, VAE node, sampler, or resolution default | The profile's source workflow graph; publish to deployed graph/registry | Recreate/restart affected API app after registry publication; next submitted workflow uses it |
| Image prompt/seed/size/step mapping or model availability | Full manifest or concurrent registry in source, then publish | Affected API app reload via process recreation/restart |
| Full versus concurrent image profile | Client MCP connection URL | New requests through that connection; does not change engine services |
| Remote Mac address and forwarded ports | `/etc/systemd/system/qwen-mac-encoder-tunnel.service` | `daemon-reload`, then a planned tunnel restart; in-flight encoder calls can fail |
| Public proxy listener or upstream port | Deployed Caddy configuration; concurrent setup code in `deploy/proxy.py` | Proxy reload; independently assess active connection behavior |

Container launch arguments and `SIMPLEGEN_CONFIG` select which registry an API
process reads. These are already configured by the deployment scripts; switching
profile does not require editing environment variables. Config files and graphs
are the maintainable settings sources, while container/service definitions wire
those sources into running processes.

There is no synchronized update transaction across these components. Keep the
previous configuration and deployed graph/registry revision available before
changing a deployment. Rollback means restoring the relevant files and applying
the corresponding process boundary in this table; restoring a file alone cannot
restore an LLM's lost KV cache.

## Configuring Radiance context and GPU cache

Edit [`deploy/swift-abliterated.conf`](../deploy/swift-abliterated.conf):

```sh
# Use the model's declared context, currently 262144 tokens.
MAX_MODEL_LEN=0
# MiB of GPU memory left unclaimed by Radiance's budget.
GPU_HEADROOM_MIB=6144
```

The launcher sources this shell-format configuration. Trailing CLI arguments
override launcher arguments. The defaults also select FP8 KV, one sequence, and
2048 batched tokens. Cache capacity is derived from the context, model state,
and available GPU memory; it is not set by a separate fixed cache-size field here.

Lower headroom allows a larger cache but leaves less room for ComfyUI. Higher
headroom leaves less room for the cache. The full context needs approximately
8.3 GiB of total cache for this model and configuration; the startup receipt is
the authority on actual capacity. A configured context limit alone does not
prove that a maximum-length request fits.

Configuration edits affect the next start, not a running process. Repository
service templates and installed systemd units are separate files: inspect the
installed unit and overrides before assuming they use the repository launcher.
Installing a changed unit also requires a systemd daemon reload before its next
start. Neither a config edit nor a daemon reload applies new cache sizing inside
an existing Radiance process.

## Cache retention and deployment

Keep the existing inference process alive to retain its current in-memory cache.
Pausing a client request does not preserve device allocations across process
replacement. The inspected server has no live cache-export endpoint, and the
recorded deployment has idle cache tiers disabled.

Radiance has host and persistent disk tier support configured with
`--prefix-cache-host-mib`, `--prefix-cache-disk-mib`, and `--prefix-cache-dir`.
Preserving a hybrid model session requires attention blocks and recurrent-state
checkpoints. A cache-preserving restart needs an independently validated restore
path with compatible model and cache layouts; merely enabling disk files is not
a guarantee that an existing session can survive redeployment. See
[the serving guide](GUIDE.md#48-finished-conversations-copied-to-host-vram-given-up-on-demand).

## Read-only inspection

```sh
# Installed launch commands and overrides.
systemctl cat radiance-swift.service comfyui.service lucebox.service
systemctl cat qwen-mac-encoder-tunnel.service

# Process and container state.
systemctl is-active radiance-swift.service comfyui.service lucebox.service
podman ps --format '{{.Names}}\t{{.Ports}}'

# Radiance's running configuration and cached sessions, when it is reachable.
curl -fsS http://127.0.0.1:8000/server_info
curl -fsS http://127.0.0.1:8000/sessions
```

The legacy `/usr/local/bin/qwen-image` wrapper temporarily stops Lucebox while
generating and restores it afterward. It does not stop Radiance, so it should
not be used as a general GPU exclusivity controller.

## Potential replacement with llama-swap

llama-swap is a candidate for model routing and backend lifecycle management;
it is not the current controller described above. Migration still needs to
preserve queue behavior, session/cache metadata normalization, stalled-stream
handling, and backend-specific launch settings. Its process swapping does not
itself preserve Radiance's KV cache. See the
[upstream project](https://github.com/mostlygeek/llama-swap) for its configuration.

The agreed implementation and progress checklist are in
[llama-swap integration](LLAMA-SWAP-INTEGRATION.md). It supersedes the earlier
proposal for an additional gateway or GPU mode controller. This operating guide
records the legacy deployment until the integration cutover is validated.
