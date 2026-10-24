# MCP compatibility adapter

The active adapter preserves the existing client URLs and HTTP Basic secret
while translating MCP tools into llama-swap image/video API calls. It owns tool
transport, upload/download links, job tracking and idempotency, not inference,
model loading, residency, GPU scheduling or KV state. Those remain in llama-swap
and its inference services. No ComfyUI server or old inference container is needed.

Progress:

- [x] Inspect old endpoint, authentication, tool names and result/upload contracts.
- [x] Implement config-based adapter and compatibility tools.
- [x] Validate real MCP handshake/auth, backend mapping, durable job recovery,
  idempotency, uploads and returned artifacts with a fake inference backend.
- [x] Start adapter on the existing ports without restarting llama-swap/backends.
- [x] Verify live listeners/auth gates and record final state; handshake/tools are covered by CPU integration tests.

Existing client endpoints are `http://192.168.2.191:4206/mcp` and
`http://192.168.2.191:4209/mcp`. Their saved Caddy configuration contains the same
bcrypt HTTP Basic account on both listeners, plus a LAN restriction. The adapter
reuses those credentials in place; secret values will not be printed,
committed or regenerated. The old proxy and inference containers stay stopped.

Legacy tool names to preserve: `generate_image`, `edit_image`, `generate_video`,
`upload_image`, `get_generation`, `list_capabilities`. Preserve optional
`blueprint`, legacy model names, seeds, request IDs, resolution/step overrides,
pending job recovery, inline images and permanent LAN download links. All 18 media workflows are exposed without requiring a client connection change.

The isolated runtime is pinned in `mcp_adapter/requirements.lock` and installed at
`build/mcp/venv`; it does not import Torch or change GPU environments. Eight CPU
integration tests pass against the real MCP SDK with fake HTTP inference. They
cover protocol/schema compatibility, all 18 workflows, Basic authentication/LAN
restrictions, returned public images/private metadata, upload tickets and retries,
image/video/camera API translation, durable request idempotency, pending recovery,
client cancellation, uncertain network failures and adapter restart behavior.

Config: `deploy/mcp/config.json`; service: `deploy/mcp/radiance-mcp.service`;
code: `mcp_adapter/`. `scripts/setup-mcp.py` installs/checks without starting any
service. The adapter submits HTTP requests directly; it adds no inference queue.
The configurable active-job bound is transport admission, not GPU scheduling.

The Basic auth accounts and LAN networks are loaded from the saved legacy proxy
configuration, selected by listener name. No new proxy runs, and no credential
values are copied into repository configuration. New uploads and outputs share
the old artifact directory so old image links remain usable. Existing input,
output and temp image filenames are read from their bounded local directories,
without starting or calling ComfyUI.

## Active endpoints and compatibility

Both previous URLs are active under `radiance-mcp.service`:

- `http://192.168.2.191:4206/mcp`
- `http://192.168.2.191:4209/mcp`

Keep the existing client URL and Authorization header unchanged. The MCP server
identity remains `comfyui-simplegen`. Basic auth is the retained MCP credential,
not the separate llama-swap API key. HTTP header credentials are not logged or
written into job records. The adapter loads its upstream key from the existing
llama-swap YAML configuration on startup.

Both endpoints expose the same current workflow catalog; the old full/concurrent
ComfyUI graph registries no longer control them. Legacy `model=krea2` and default
`blueprint=kreation` select the current canonical Q4 `kreation` service;
`kreation-full` explicitly selects the original FP8 variant. `qwen-image-2.1`
selects Qwen generation or editing according to the tool; `kroma-0.3` selects
original Kroma. Existing Flux2/Moss/Kroma 0.3.1 blueprint aliases remain accepted.

Use the six original tools unchanged. New `run_workflow` exposes camera control,
ESRGAN, Z-Image and other variants, with typed controls and upload/artifact image
references. All calls still go through llama-swap, preserving its residency
matrix. This adapter does not provide LLM chat tools or replace llama-swap's
separate built-in documentation MCP endpoint.

Outputs use the same permanent `/images/<job>/<image>` and `/media/<job>/<video>`
LAN links. Metadata and compatibility `recipe_url` remain behind Basic auth;
the latter is a request record, not an executable JSON workflow recipe. Completed
legacy job records/artifacts can still be recovered. Previously interrupted jobs
are marked uncertain and never resubmitted automatically.

An expired client call can recover through `get_generation`. Reusing a request ID
with different prompt/seed/input/controls is rejected. Adapter restart preserves
completed jobs and retry identities; interrupted submissions are uncertain, not
silently regenerated. Fresh inputs can use short-lived upload tickets without
putting base64 bytes in model context. Public image links and upload tickets keep
the original LAN restriction and bounded file access.

## Activation and verification

The system unit is enabled. Live health checks on both ports return 200;
unauthenticated MCP calls return 401 with the expected Basic challenge. The saved
bcrypt hashes are valid and are reused directly, not regenerated. Real protocol,
tools and authentication behavior passed eight CPU integration tests with test
credentials and a fake inference backend. No new live GPU generation was needed.

llama-swap PID 2068841 stayed unchanged during activation, and Radiance/Z-Image
remained resident. All four old MCP/proxy/media containers remain stopped with
restart policy `no`. Only the new thin adapter service was started. Local evidence:
`build/mcp/activation.json`. No client settings or secrets were changed.

Configuration/code changes take effect on an adapter restart; this restarts only
`radiance-mcp.service`, not llama-swap or its resident models. An adapter restart
can interrupt outstanding media HTTP requests, so arrange idle MCP work first.
Keep the legacy proxy-config volume while it remains the configured credential
source. The old proxy container itself is not required or started.

Read-only checks:

```sh
systemctl status radiance-mcp.service --no-pager
build/mcp/venv/bin/python -m mcp_adapter --config deploy/mcp/config.json --check
build/mcp/venv/bin/python -m unittest discover -s tests/mcp -v
```

The check command prints endpoint/catalog information only, not credential values.
