# Routing and configuration

The router is radiance manager (`build/bin/radiance-manager`, [MANAGER.md](MANAGER.md),
[deploy/manager/README.md](../deploy/manager/README.md)), on `:8000` since 2026-11-15. llama-swap,
which it replaced, was removed on 2026-11-16 with its configuration, unit, scripts and rollback;
there is no second router.

The manager owns model IDs, keys, proxying, the worker processes and the memory between them.
Each engine owns its own admission, batching and in-process KV cache. The manager starts the
`radiance` engine directly for every model (`build/bin/radiance --config radiance.conf
--served-model-name NAME --port P`); there is no launcher or media service in between. The MCP
adapter calls the manager's APIs and owns no GPU model. A worker's stop saves its KV into the
manager's hot cache, and its next start adopts it.

## Configuration sources

| Setting | Source |
| --- | --- |
| Served models and every engine option | `radiance.conf` `[global]`, `[text]`/`[image]`, `[model:NAME]` |
| Aliases, listing, capabilities, limits, start policy, a high-quality variant (`high-quality`) | `radiance.conf` `[manager:NAME]` |
| The manager's own options (listen, keys, timeouts, the host-RAM pool, VRAM blocks) | `radiance.conf` `[manager]`; defaults in `radiance.defaults.conf` |
| Public IDs besides the models (krea2-<profile> from the LoRA profiles, krea2-edit, qwen-edit, radiance-swift-ftp, -ftp-nothink) | `routes.toml` |
| API keys | `runtime/manager/api-keys` (0600, not in git) |
| Image models' endpoints and adapters | `radiance.conf` `[model:NAME]`: `image-encoder-url`, `image-vae-url`, `image-vae-sha256`, `lora-profile`, `image-edit-lora*` |
| Each image model's LoRAs and named stacks | `lora.conf` (`[krea2]`, `[krea2:PROFILE]`; `scripts/lora-profile.py`) |
| Calibration the memory plans use | `runtime/mem/calib.json` (`mem-calib`) |
| Each engine's `context_length` for `/v1/models` | `runtime/manager/model-meta.json` (written by the manager) |

`radiance-manager --print-config` and `radiance --config radiance.conf --served-model-name NAME
--print-config` show the resolved values and where each came from. `systemctl reload
radiance-manager` applies an edit: routing at once, and a worker whose resolved options changed
restarts when idle. A rebuilt engine reaches the workers by `POST /manager/restart`.

## Residency and admission

Every model may be resident with every other; requesting one never stops another. Memory between
them is the manager's (`mem-arbiter = manager`, docs/MANAGER.md §12): a claim for VRAM is planned
from every engine's report and served by park orders to idle engines (idle KV, arenas,
conditioning, layer groups), and an exit order only as the last rung. Each model's limit is its
engine's own `max-queued-requests + max-waiting-requests` (or `max-in-flight`), so the manager adds
no queue: past it the answer is 429 with Retry-After, and a request for a model that is starting
is held up to `hold-timeout-s`, then 503 with Retry-After.

Text uses shared dynamic KV capacity, not a fixed slice per request. Admission includes rendered
prompt, allowed output, cache rounding and lookahead. Transient capacity waits by default.
[Waiting and image API contract](API_REFERENCES_AND_WAITING.md) and
[image envelopes](IMAGE_VRAM_BUDGETS.md) describe the behaviour.

Krea LoRA profiles come from `lora.conf` (radiance.conf's `lora-conf` for krea2); ordering and strength
come from that registry. Clients select named `lora_profile` values, not checkpoint paths. Qwen and
Kroma have no Krea LoRA registry and reject that parameter.

High quality is an MCP tool argument, not a model ID or an HTTP field. `[manager:krea2]`'s
`high-quality = krea2-hq` sends a `generate_image` or `edit_image` call with `quality: "high"`,
through `krea2` or any route to it, to `[model:krea2-hq]`, the 8-bit container, after the route's
`set` and `defaults`: model `krea2-skye` with quality high is krea2-hq with the skye stack. The MCP
layer passes it as a flag of its in-process call into the routing; the HTTP API cannot set it, and
an HTTP body's or form's OpenAI `quality` (or a route's `set` of it) reaches krea2 as before.
krea2-hq is its own worker, started only by such a call (or a request naming it exactly), never
listed, and reads krea2's lora.conf sections (`lora-conf-model = krea2`).
[MANAGER.md §3.3](MANAGER.md) has the rules.

## Read-only inspection

```sh
systemctl status radiance-manager --no-pager
curl -s localhost:8000/health
scripts/radiance-capacity.py --brief          # every model's state, queue and VRAM; reads the key itself
build/bin/radiance-manager --check            # the configuration loads and every worker resolves
```

With the key, `GET /manager/status`, `/running` and `/v1/models` show the catalog and state.
`/upstream/<model>/server_info` answers only from a running model and never starts one (409
otherwise). The engines' `/admin/*` routes are loopback-only and never proxied (403 through the
manager); `scripts/radiance-capacity.py` reads `/admin/mem` from each worker's own port.

Keep API credentials out of output and command arguments. Do not restart, stop, or discard KV as
part of routine inspection.
