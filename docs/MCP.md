# Radiance MCP

MCP is implemented in the `radiance-mcp` Rust library crate (`mcp/`) and hosted by
`radiance-manager` at `/mcp` on its existing HTTP listener. It uses the manager's
API keys. There is no MCP executable, Python environment, separate service,
workflow registry, or second inference router.

## Connecting

Endpoint for this deployment: `http://192.168.2.191:8000/mcp`.
Use the same Bearer key as the manager's native APIs. Keys remain in the configured
`api-keys-file`; do not put them in a checked-in client configuration. The previous
4206/4209 listeners and their Basic accounts have been retired.

The transport follows [MCP Streamable HTTP](https://modelcontextprotocol.io/specification/2025-11-25/basic/transports),
using stateless JSON responses. Initialize with
protocol version `2025-11-25` (also accepts `2025-06-18` and `2025-03-26`). Send
`Content-Type: application/json` and `Accept: application/json, text/event-stream`.
Notifications return an empty HTTP 202. GET on `/mcp` returns 405: no unsolicited
SSE stream or session is maintained. A supplied browser Origin must equal the
configured `mcp-public-url`; Host and forwarded headers cannot grant access.

## Tools

The normal MCP initialize/tools-list handshake supplies everything needed to call
a tool. No information, capabilities or workflow tool must be called first.

- `generate_image(prompt, image?, model?, seed?, steps?, resolution?, stages?, lora_profile?, request_id?)`
- `edit_image(prompt, image, model?, seed?, steps?, resolution?, lora_profile?, request_id?)`
- `upload_image()`
- `get_generation(generation_id)`

`model` choices come from the manager's current routing registry and image
capabilities, including aliases and presets. Hidden models are excluded. An edit
preset is offered for editing, not text-to-image. Reloading the manager catalog
changes the next `tools/list` response; clients which cache schemas should refresh
or reconnect after catalog changes. There is no separate MCP model-name table.
Unknown model errors include valid choices directly.

Configured defaults here are `krea2` for generation and `qwen-image` for editing.
Krea's normal generation profile omits the Realism LoRA for a cleaner appearance.
For optional realism at strength 0.3, select `model: "krea2-realism"` directly (the
same worker), or use `model: "krea2", lora_profile: "realism"`. The preset is included
in the MCP model choices, and the tool description explains this default/opt-in.
The `skye` and `anygles` custom stacks retain their existing stronger realism settings.
For an experimental two-sampler continuation, select `model: "krea2-dual"`. It uses
Euler for the first half of the steps and DPM++ 2M for the remainder, carrying the
same latent without fresh noise or a VAE round trip. Start with 8 steps (4 + 4).
This preset supports Krea generation without references; grain reduction is not established.
Without a valid configured default the schema requires an explicit model. Omit
steps, size, seed and LoRA profile to retain engine defaults. `resolution` takes
`WIDTHxHEIGHT`; the engine validates its actual supported sizes. There is one
selector, `model`, with no legacy `blueprint` or `run_workflow` abstraction.

## Image inputs: choose a source and call directly

Both `generate_image` (optional references) and `edit_image` (required images) accept
one `image` source or an ordered list mixing any of these forms:

```json
{"prompt":"Make a new coastal scene using this palette", "image":"https://example.org/palette.png"}
```

```json
{"prompt":"Change the sky; preserve the building", "image":"data:image/png;base64,<actual base64 bytes>"}
```

```json
{"prompt":"Combine these subjects", "image":["<returned image reference>", {"base64":"<actual base64 bytes>","mime_type":"image/jpeg"}]}
```

Replace placeholders with actual values. For raw base64 use exactly `base64` and
`mime_type`; supported MIME types are `image/png`, `image/jpeg` and `image/webp`.
The MIME type must match the bytes. A data URL already carries its MIME type.
References are copied exactly from earlier results. List order is preserved.
Use a URL or returned reference when available to keep image bytes out of model
context. No preparatory upload or discovery tool call is needed for these sources.

For a file **on the caller's machine**, call `upload_image()`, PUT original bytes
to `upload_url`, and pass the response's `image` reference to either tool. A local
path is neither transferred by MCP nor readable from a different machine; raw
filesystem paths and `file:` URLs are rejected. Tickets expire after ten minutes,
authorize only their own binary PUT, and permit identical-byte retries.

With `image` omitted, `generate_image` uses `mcp-default-image`. With `image`
supplied, both tools use `mcp-default-edit` unless `model` is explicit. An explicit
model must support image inputs. Krea's worker selects its identity-edit pipeline
for image inputs; the `krea2-edit` preset also names that mode explicitly. Describe
the desired result and each reference's role in `prompt`.
The manager uses the native generations or image-conditioned endpoint as needed.
Krea uses Identity Edit V2. With reference inputs, `generate_image` places the last
reference beside the output canvas so identity can carry into a new composition;
`edit_image` aligns it with the output to retain the source layout. With two Krea
references, pass the scene first and the person second: the scene remains aligned
in both tools. Both use identity reference boost 2 (scene boost 1), default 8 steps.
These placement defaults do not change Qwen's unified image-conditioning path.
Native Krea image calls may override `reference_position` with `aligned` or `beside`.
The `edit` LoRA profile contains only V2; text-generation profiles keep their
existing style stacks with the identity adapter replaced by V2.

### Fetch and payload limits

Images must be PNG, JPEG or WebP, at most 100 MiB each; combined encoded inputs
obey `max-body-mib`. HTTP(S) URLs are fetched from the manager's network, including
reachable LAN services; they must be accessible without a custom Authorization
header. No manager key, cookies or proxy credentials are forwarded. Credentials
embedded in URLs and non-HTTP(S) redirects are rejected. Downloads allow at most
three redirects, 30 seconds per HTTP request, and enforce the byte limit even
without Content-Length. Image bytes are checked rather than trusting Content-Type.
URLs are fetched once per submitted job; a matching `request_id` retry recovers the
existing job instead of fetching mutable URLs again.

Image links are unguessable bearer capabilities: anyone with a link can view that
image while it remains stored. RPC and job recovery require manager authentication.
Retain returned references and seeds in the conversation; display image links to
the user.

## Jobs and storage

Inference goes through the same manager routing, preset rewriting, worker startup
and admission as `/v1/images/generations` and `/v1/images/edits`. MCP does not make
a loopback HTTP call or run its own scheduler.

A job is durably recorded before dispatch. After `mcp-wait-seconds`, an unfinished
job returns `status: pending` and `generation_id`. Poll `get_generation` to recover
it. Dropping the MCP connection does not cancel an already submitted media job.
For recovery when the response itself is lost, supply `request_id` on the original
call and repeat that same call with the same key and arguments. Concurrent retries
share a single submission. A key reused with different arguments returns an error.
Omitting `request_id` gives each call a new job; never retry a lost response blindly.

After manager interruption, a pending record becomes `submission_unknown`; it is
never replayed automatically. Capacity errors preserve HTTP status and Retry-After
in the tool result. A failure does not trigger a fallback backend or automatic retry.

Images and job records live in `mcp-store`, relative to `radiance.conf` (default
`runtime/manager/mcp`). Directories are private and files mode 0600. Completed jobs
leave memory after persistence and are recovered from disk. Images/records are
retained until explicitly deleted; there is no automatic expiry for completed images.
`mcp-max-jobs` bounds active jobs and is set at manager startup. Binary uploads
are limited to two simultaneous transfers; combined edit payloads obey the
manager's `max-body-mib` limit. Other MCP settings
are read from the current config. No worker-protocol change is required.

## Build, validation and activation

`cargo test --workspace --locked` exercises the MCP crate and the manager's
fake-worker integration. The normal whole-tree build links the crate into the
single manager binary; CTest's `manager_cargo_test` includes both crates.

The old Python MCP service, code, config, setup script, virtual environment and
adapter tests were removed on 2026-11-16. Its images were moved to
`/root/radiance-mcp-images-backup-20261116T044541Z`; obsolete job records, caches
and credentials were deleted. The old ports are closed.

The replacement requires starting the rebuilt manager. A config reload or worker
rolling restart cannot add routes to a running manager binary. Restarting the
manager also restarts its workers; arrange that separately with the operator.
Fake-worker tests validate transport/routing/storage, not live GPU image quality.

Deployment verified on 2026-11-16 after the authorized manager restart (PID 1111594):
LAN and loopback initialize/tools-list returned 200, the supplied `local` Bearer
credential authenticated, and a binary upload round-tripped through the LAN media
route. The test image was deleted. Port 8000 is listening; 4206/4209 are closed.
The whole-tree build succeeded, 89 Rust tests passed, and the rebuilt manager's
check, server/config and deployment-path tests passed. The pre-existing Qwen image
architecture graph-fingerprint test still fails; no live GPU generation or image
quality qualification was performed in this change. Legacy stopped Podman
container definitions remain because Podman refuses its cached boot ID and its
host API socket is unavailable; their MCP-specific volume data was removed.

## Related image variations (2026-11-16)

Both image tools accept `variations` (total images, 1–4, including the original) and
`branch_at_percent` (greater than 0 and less than 100, default 50 only when variations > 1).
For example, add `"variations": 4, "branch_at_percent": 75` to a normal generation or edit call.

`generate_image` takes `stages` for Krea text to image (no image input, no variations): the
opening denoising steps run on smaller canvases and the rest at `resolution`
(docs/IMAGE_STAGES.md). Each stage is `{"scale": 0.25, "steps": 2}` or
`{"size": "512x512", "steps": 2}`. Omit it for the model's default (krea2 stages 2048x2048 on
its own); `"stages": []` asks for unstaged generation, every step at the full size.
The same fields are custom extensions on Radiance's OpenAI-compatible
`/v1/images/generations` and `/v1/images/edits` routes; they are not standard OpenAI parameters.

The percentage describes denoising steps shared before branching, rounded to the nearest whole
step while retaining at least one shared and one finishing step. Higher percentages share more
work and aim for closer, faster variations. It is not a percentage of model layers, wall time,
or image similarity. An eight-step request at 75% shares six steps; four images require fourteen
denoising evaluations rather than thirty-two, plus four image decodes. Actual speed and quality
are unqualified pending the user's sampling tests.

The first image follows the ordinary trajectory. Additional images resume at the same sigma
from the shared clean estimate with fresh seeded noise. Prompt/reference preparation is shared;
suffixes run serially in one lane. Supported paths are auxiliary Krea, Qwen and Kroma flow Euler
generation and image-conditioned operations. Masks and the optional dual sampler are refused.
Use `n=1` with variations. These are related alternatives, not independent full-seed generations.

Responses include each image's seed plus `branching` metadata: `prefix_seed`, `requested_percent`,
`shared_steps`, `total_steps`, `effective_percent`, and `denoiser_evaluations`. To reproduce a
child, repeat the complete request with its original prefix seed, count and split; its child seed
alone is insufficient. Streaming completed events include the current evaluation count.

Design references: Diffusers' [FlowMatch Euler scheduler](https://huggingface.co/docs/diffusers/api/schedulers/flow_match_euler_discrete)
and [implementation](https://github.com/huggingface/diffusers/blob/main/src/diffusers/schedulers/scheduling_flow_match_euler_discrete.py)
provide the clean-estimate/fresh-noise flow update. This implementation applies a single such
update per branch. Copying a latent and changing the seed alone would not vary deterministic Euler.
[Progressive Seed Pruning](https://www.vision.caltech.edu/psp/) studies a different, reward-guided
strategy; its results do not establish the quality or speed of these Radiance variations.
