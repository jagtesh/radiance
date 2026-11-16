# MCP adapter to radiance manager

The production adapter serves the existing client URLs:

- `http://192.168.2.191:4206/mcp`
- `http://192.168.2.191:4209/mcp`

`radiance-mcp.service` runs `mcp_adapter` with `deploy/mcp/config.json`. It forwards
requests to radiance manager at `http://127.0.0.1:8000` (authenticated): image generation
uses `/v1/images/generations`, edits use `/v1/images/edits`, and the existing video
compatibility path uses `/upstream/<model>/v1/videos`. Model IDs and aliases remain
unchanged. Unsupported workflows return the native API's disabled-route error.
There is no direct tensor worker, ComfyUI graph execution, or backend fallback.

The adapter owns MCP transport, upload/download links, request identity and job
recovery. Native engines own inference; radiance manager owns routing and residency.
LoRA names/defaults come from `deploy/lora-profiles/krea2.json`, the same
catalog used by native Krea auxiliary configurations.

The existing `generate_image`, `edit_image`, `generate_video`, `upload_image`,
`get_generation` and `list_capabilities` tools remain available. `run_workflow`
provides the complete catalog. Legacy model names still resolve to canonical IDs.
Qwen Edit accepts one filename or an ordered list of two filenames in `image`.
Other current edit models keep their own reference limit; the catalog exposes it.
`resolution="1024x1024"` works for image generation and edits; omission preserves
backend defaults. References remain upload filenames or existing artifact paths,
so image bytes need not enter model context.

Seed, steps, size, LoRA profile and reference order reach the public API unchanged.
Request IDs retain idempotency, including the ordered hashes of all references.
Ambiguous submissions are never automatically replayed. Capacity failures retain
`Retry-After` as `retry_after` in the recoverable result. Completed artifacts remain
available through permanent LAN image/media links; request records require auth.

HTTP Basic accounts and LAN policy are read from the saved legacy Caddy
configuration. The manager's API key is read from the `api-keys-file` that `radiance.conf` names
(`radiance_config` in `deploy/mcp/config.json`), which also gives the catalog used when the manager
does not answer at startup; secrets are not copied, regenerated or logged. `/health` and every job
record name the backend `radiance-manager`. Old proxy/inference containers remain
stopped. Keep the credential-source volume and existing artifact storage.

## Deployment status

On 2026-11-16 the adapter moved from llama-swap's config.yaml to radiance.conf and its backend
label to `radiance-manager`; restarted at 03:29 UTC, `/health` answered
`{"status": "ok", "backend": "radiance-manager"}`. Its tests are `tests/mcp` (ctest
`mcp_adapter_test`).

The first deployment, kept as a record:

On 2026-11-11 at 17:03:32 UTC, `radiance-mcp.service` was active with PID 964012.
Both listeners returned health 200 with backend `llama-swap`; unauthenticated MCP
requests returned 401. llama-swap remained PID 952680 throughout activation.
The unit is enabled. External client reconnection has not been verified, and no
live generation was run during this deployment.

Eight focused CPU/mock checks passed for native HTTP fields, two ordered multipart
references, single-image compatibility, per-model limits, schema compatibility,
LoRA selection, artifacts, idempotency and `Retry-After`. Configuration-only checks
also passed. Start/restart only `radiance-mcp.service` for adapter code changes;
arrange idle jobs because outstanding media requests can be interrupted. Router
configuration changes use `systemctl reload radiance-manager` and do not require an
adapter restart unless its upstream credentials or catalog change.
