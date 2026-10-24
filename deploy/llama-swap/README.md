# Unified local inference

llama-swap owns routing and service lifecycles on port **8000**. Every inference
service has its own queue and configuration. There is no additional gateway,
GPU mode controller, or shared request queue.

## Model catalog

| Model ID | Alias | Service |
|---|---|---|
| `radiance-swift` | `swift-abliterated` | Swift 1.5 MXFP4 with DFlash2; 262144-token model context |
| `comfy-flux2` | `flux2-klein-4b` | Flux2 Klein Q4 workflow |
| `comfy-qwen-image` | `qwen-image` | Qwen Image 2.1 generation |
| `comfy-qwen-edit` | `qwen-edit` | Qwen Image 2.1 editing |
| `comfy-krea2` | `krea2` | Kreation Q4 workflow with its three LoRAs |
| `comfy-kroma` | `kroma-031` | Kroma 0.3.1 Q4 workflow |
| `comfy-moss` | `moss-image-sft` | Moss INT8 workflow |

Only one inference service is resident at a time. Switching finishes active
requests before unloading their service. Idle unloading and automatic config
watching are disabled. Aliases use the same process as their canonical ID.
Only one Radiance checkpoint is currently available; additional Radiance models
can be added with separate profiles and routing entries when their files exist.

The image graphs are snapshots of the previously deployed concurrent profile.
They now run with exclusive GPU ownership. The legacy full-profile/video and
MCP interfaces are not exposed by this initial OpenAI integration. Their source,
containers, volumes and workflow registries are retained for rollback; old MCP
clients must not be told that their interface is transparently preserved.

## Ownership

- `config.yaml`: model IDs, aliases, readiness paths, swap rules and API keys.
- `profiles/radiance-swift.json`: Radiance weights, context/headroom, native queue
  bound, response choices, batching and reasoning settings.
- `profiles/comfy-*.json`: private engine command/port, selected workflow, queue
  size, upload/wait/execution/cancellation deadlines.
- `workflows.json` and `workflows/*.api.json`: image node bindings, weights,
  encoders, sampler, resolution and step defaults.
- `llama-swap.service`: supervise the router and its child processes. Legacy
  standalone inference units are disabled and conflict with this unit.

Profile files are read on each model-service start. Workflow graphs are read
when their corresponding image service starts. An already resident service keeps
its old settings until it is unloaded and started again. The standalone
`deploy/swift-abliterated.conf` is not read by the new Radiance profile.
Change context or headroom here, not in the old installed hardcoded override.

Radiance admits at most five unfinished requests, runs one sequence and allows
one response choice. Its native scheduler owns queue behavior; the old Python
router's 120-second queue-wait policy is not imposed on it. Each image service
runs one job with up to four waiting requests, a 120-second queue deadline,
15-second upload deadline and 900-second execution deadline. These are local
service settings, not llama-swap concurrency limits. The router's higher
per-model limit lets the service return its own queue-full response.

Each image service owns a private ComfyUI engine and only its configured graph.
It waits for history completion and downloads the final image before replying.
Results use `b64_json`, so they remain usable after unloading. An active client
disconnect interrupts its private job; a queued disconnect never submits work.
If cancellation cannot settle, that private engine is stopped and the service
fails readiness. An uncertain submission is never automatically retried.
If an engine fails readiness after startup, unload that model through the
llama-swap UI or `POST /api/models/unload/<model-id>` before retrying. This
recreates the service on demand; do not restart its private engine separately.

## Calling the API

Use `http://192.168.2.191:8000/v1` from LAN clients or
`http://127.0.0.1:8000/v1` locally. The API key list is in `config.yaml`; the
initial local deployment retains the previous `local` credential. Change keys
in that file as part of a planned router restart/reload.

`GET /v1/models` lists canonical IDs. Chat uses `/v1/chat/completions` with
`model: radiance-swift` or `swift-abliterated`, including normal streaming.
Images use `/v1/images/generations` with JSON fields `model`, `prompt`, optional
`seed`, `size`, `steps`, and `response_format: b64_json`. Only `n: 1` is supported;
size/step overrides must be supported by the selected workflow. Defaults come
from its graph. `quality` accepts `auto` or `standard`.

Editing uses `/v1/images/edits` with multipart fields `model: comfy-qwen-edit`,
`prompt`, an `image` PNG/JPEG/WebP file, and optional `seed`, `steps`, `n: 1` or
`response_format: b64_json`. The original image is content-addressed on upload.
There is no asynchronous job-submission endpoint: the HTTP response represents
completed GPU work, not an accepted background submission.

llama-swap's `/running`, `/logs/stream/<model-id>` and `/ui/` expose process state
and logs. Backend-specific diagnostics are available through
`/upstream/<model-id>/...`; requesting a stopped backend there can load/swap it.
Use `/running` for observation that should not cause a swap. API health indicates
router health; each model's `/health` is checked separately during startup.

## Install and verify

From `/opt/radiance`:

```sh
python3 scripts/setup-llama-swap.py
build/llama-swap/llama-swap -config deploy/llama-swap/config.yaml -validate
build/llama-swap/venv/bin/python -m unittest discover -s tests/inference -v
```

Setup downloads checksum-pinned v266 and installs the locked Python runtime;
it does not start services. `--check` on `python -m inference_service --config
<profile>` validates a profile and prints its command without launching it.

The following command performs a disruptive cutover, saves a rollback inventory,
stops/disables competing legacy inference units, stops legacy image containers,
installs the router unit and enables/starts it:

```sh
sudo bash scripts/deploy-llama-swap.sh
```

The existing remote-encoder tunnel remains a dependency. GPU/render-device setup
is reused. No models or legacy containers/volumes are deleted.

`scripts/smoke-llama-swap.py` runs real inference through the router, exercising
all image services and ending with Radiance. It saves PNGs and JSON evidence in
`build/llama-swap/smoke/<timestamp>/`. `--fast` uses one sampling step and checks
wiring only; omit it to exercise configured workflow defaults.

## Changes, cache and rollback

Changing `config.yaml` needs a planned router restart or SIGHUP. **v266 reload
shuts down the old routers and can stop inference processes.** It is not a
cache-preserving update. Profile edits can instead take effect on the next
ordinary unload/load of that service. Never unload an LLM expecting to keep its
in-memory KV cache. Persistent restoration remains a separately unvalidated
backend feature.

Do not use `inference-switch`, the old `qwen-image` wrapper or standalone
Radiance launchers while this stack is active. They are retained legacy tools,
not alternate lifecycle owners. Do not enable standalone ComfyUI or Radiance
units alongside the router. Shared LLM/image residency is not yet validated;
change coexistence rules only after testing the selected profiles' peak memory.

Rollback inventory is saved under `build/llama-swap/rollback/<timestamp>/`, with
original unit files and their previous enablement/active-state records. Stop
and disable `llama-swap.service` first. Restore saved unit files if needed and
run `systemctl daemon-reload`. Re-enable only units recorded as enabled, then
start the intended legacy engine. Restore legacy image containers with
`podman start <name>` if returning to those interfaces. Do not start all engines
together. Stopped containers retain their original configuration and volumes.
Rollback restores ownership/settings, not a lost LLM cache.

See [the integration checklist](../../docs/LLAMA-SWAP-INTEGRATION.md) for commit,
test and live-validation progress, and
[the legacy operating guide](../../docs/ROUTING-AND-CONFIG.md) for the old paths.
