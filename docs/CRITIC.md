# A reserved visual-critic lane in the resident Swift process

`radiance-swift-critic-2k` is an internal alias of `radiance-swift`. Both names
resolve to one llama-swap model entry, one child process and one set of model
weights. The critic is not a second model entry or a second Radiance server.

The implementation is prepared for activation. Live router configuration and
the current backend are not changed by preparing it.

## Limits and queues

The candidate profile preserves `--max-num-seqs 1` for normal work and adds
`--critic-concurrency 1`. Radiance declares two physical sequence slots and
admits at most one normal request and one critic concurrently. Normal requests
cannot borrow the critic reservation; extra critics wait in their own queue.
The critic HTTP admission cap is eight unfinished requests, including its one
active request. The existing normal admission cap stays five. A full lane
returns 429 with Retry-After without taking the other lane's admission places.

Critic requests enforce these limits in Radiance:

- At most **2048 input tokens**, including the chat template and expanded image
  tokens. Oversized inputs are rejected before submitting GPU inference.
- At most **128 output tokens**, independently of the normal model context.
- One answer, no tool calls, thinking disabled.
- No prefix lookup, state snapshots or publication to the conversation cache.
  Active decoding still uses KV/recurrent state, released after completion or
  cancellation.

The `2k` label denotes the input bound: the complete request can use up to 2176
positions including output. The added lane needs a sequence's bounded working
state and existing shared GPU scratch; it does not duplicate weights or allocate
a separate full-context KV pool. Both lanes use the existing paged pool. They
share compute and memory bandwidth; concurrency is not a promise of simultaneous
independent GPU execution or unchanged latency.

## Private route

Use this authenticated llama-swap passthrough:

```text
POST /upstream/radiance-swift-critic-2k/internal/critic/chat/completions
```

It resolves the alias to the existing Swift process. The native private handler
forces critic classification and bounds even if a caller supplies conflicting
settings. The candidate router's `upstream.ignorePaths` refuses this path with
409 when the backend is not already ready, instead of starting a model swap.
The path bypasses llama-swap's public global inference concurrency semaphore;
the native critic queue owns admission and execution. The shared router process
admission ceiling remains 32, above the two native admission queues combined.
The alias is omitted as a separate entry from `/v1/models` by keeping
`includeAliasesInList: false`. This is a hidden workflow path, not a separate
authentication boundary.

The standard `/v1/chat/completions` endpoint also accepts the alias through
`filters.setParamsByID`, which forces `request_class: critic`. It still passes
through the public global concurrency gate. Nested tools should use the private
path above. Omit `model` in the private request body or use `radiance-swift`;
the passthrough selects the backend by URL and does not rewrite the body.

The experiment client checks `/running` and the backend's `/server_info` before
submitting a review. It rejects an unloaded backend or an older backend lacking
the reserved lane. It does not stop, start or unload models. Example after
activation, from the Radiance repository:

```sh
build/mcp/venv/bin/python -m experiments.previewdiff \
  --critic-config experiments/previewdiff/radiance-swift-critic-2k.json \
  --image /absolute/path/generated.png --prompt 'The requested scene' \
  --output /absolute/path/new-review-directory
```

## Prepare and activate

Build the native engine and affected tests, then prepare a candidate without
touching live services:

```sh
cmake --build build --target radiance server_test sched_test config_test -j4
build/mcp/venv/bin/python scripts/prepare-critic-route.py
```

This copies the **binary only** to `build/critic-2k/bin/radiance`, writes a
candidate full router config at `build/critic-2k/config.yaml`, validates it with
the installed router, and records source/config/binary hashes. Existing model
paths and plugin home remain in the candidate profile.

Activation requires replacing the served router configuration with the validated
candidate and reloading the router/backend once. The currently running backend
was declared for one physical sequence; its second slot cannot be added merely
by renaming requests. That one-time restart loses its live conversation KV.
Subsequent critic calls reuse the one resident model. Activation and real GPU
coexistence/latency checks remain pending; CPU tests do not certify those.

## Tool nesting and residency

A normal tool turn ends before the tool executes, so its retained conversation
does not normally occupy an active sequence slot. The reserved lane additionally
allows a critic to enter while a normal request is still open. A second critic
queues behind the first. Cancellation returns its admission place and working
state.

The existing residency matrix still applies. Swift may coexist with Qwen
Image/Edit, Kreation, MOSS or Z-Image. Exclusive heavy image/video backends evict
Swift, so their critic call must fail fast through the loaded-only private path,
hand residency back between phases, or use the Mac critic. Increasing concurrency
does not make an otherwise forbidden combination fit in VRAM. This feature does
not widen the residency matrix.

## Verification

Native host tests cover the actual scheduler's N=1/C=1 reservation, queued second
critic, normal isolation, no critic snapshots/publication, complete state release,
expanded-image input limits, output caps and independent HTTP admission queues.
The actual pinned llama-swap binary is tested with a CPU-only backend: global
concurrency one, a normal request held open, two serialized critic calls reaching
the same PID, no separate catalog entry, and 409 rather than a backend launch
when unloaded. Client tests verify no-autoload behavior, lane readiness, private
dispatch and failure on truncated JSON without retry. These are routing/state
contracts, not defect-detector accuracy or GPU performance measurements.
