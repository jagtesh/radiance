# MCP compatibility adapter

The requested adapter preserves the existing client URLs and HTTP Basic secret
while translating MCP tools into llama-swap image/video API calls. It owns tool
transport, upload/download links, job tracking and idempotency, not inference,
model loading, residency, GPU scheduling or KV state. Those remain in llama-swap
and its inference services. No ComfyUI server or old inference container is needed.

Progress:

- [x] Inspect old endpoint, authentication, tool names and result/upload contracts.
- [x] Implement config-based adapter and compatibility tools.
- [x] Validate real MCP handshake/auth, backend mapping, durable job recovery,
  idempotency, uploads and returned artifacts with a fake inference backend.
- [ ] Start adapter on the existing ports without restarting llama-swap/backends.
- [ ] Verify live handshake/capabilities and record final state.

Existing client endpoints are `http://192.168.2.191:4206/mcp` and
`http://192.168.2.191:4209/mcp`. Their saved Caddy configuration contains the same
bcrypt HTTP Basic account on both listeners, plus a LAN restriction. The adapter
will reuse those credentials in place; secret values will not be printed,
committed or regenerated. The old proxy and inference containers stay stopped.

Legacy tool names to preserve: `generate_image`, `edit_image`, `generate_video`,
`upload_image`, `get_generation`, `list_capabilities`. Preserve optional
`blueprint`, legacy model names, seeds, request IDs, resolution/step overrides,
pending job recovery, inline images and permanent LAN download links. New workflows
will also be exposed without requiring a client connection change.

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
