# Dynamic GPU budgets and text concurrency

Current reservation settings are in [IMAGE_VRAM_BUDGETS.md](IMAGE_VRAM_BUDGETS.md).
Historical qualification and failures are in [TASKS.md](../TASKS.md#2026-11-02).

The `shared` mode lets one Radiance text model coexist with the image models
listed in `deploy/llama-swap/gpu-policy.json`. The `text` mode removes every image
and video model from the router catalog. Both use continuous batching and a shared
KV pool, with a configured limit on simultaneous text requests. Dedicated critic-slot
reservations are disabled in these profiles; agent requests use the normal lane.

Generate and switch modes with the system Python (requires PyYAML):

```sh
sudo /usr/bin/python3 /opt/radiance/scripts/inference-mode.py shared --apply
sudo /usr/bin/python3 /opt/radiance/scripts/inference-mode.py text --apply
```

`gpu-policy.json` configures the default text concurrency per model. The selected
default is twelve total requests for Swift and Qwen AMD. `--concurrency N` overrides both models
and changes the text admission limit and physical sequence capacity.
Switching modes restarts llama-swap and its children, discarding their in-memory
state. Rendering without `--apply` writes configuration without signaling services.
The service reads `runtime/llama-swap/active.yaml`. Each model's `cmd` in that file
starts `build/bin/radiance` directly: the renderer resolves the profile under
`deploy/llama-swap/profiles/` and appends `--gpu-policy PATH` (plus
`--gpu-peak-mib N` for an image model). There is no launcher process and no
generated per-mode profile; a profile edit takes effect after the mode is rendered
again and the router reloads.

## Memory contract

A text worker registers its initial maximum physical KV budget. An image worker
must acquire an explicit model-specific peak envelope before loading. Each engine
takes its own lease at startup from `--gpu-policy`: admissions are serialized with
a process-shared file lock under the policy's absolute `state_directory`, and an
image engine requests a smaller KV budget from the resident text engine. It loads
its model only after both the text engine confirms the physical budget and device
telemetry shows adequate free VRAM. Driver release can lag unmapping; admission
waits for that release.

Reservations last for the image worker's entire residency, including idle time,
because its next inference can allocate more than its current footprint. Stopping
that worker returns its reservation and grows the text cache. Loading an alternative
image worker changes the reservation. The existing routing matrix still determines
which model combinations are compatible; byte budgets further restrict admission.
Unprofiled image/video workflows remain exclusive and do not receive inferred
coexistence permissions.

The current image policy derives reservations from sampled no-LoRA workload peaks,
1536 MiB headroom and enabled LoRA tensor allowances. Resolution tiers and profile
overrides are described in [IMAGE_VRAM_BUDGETS.md](IMAGE_VRAM_BUDGETS.md). The
PyTorch allocator cap is bounded by the reservation minus 512 MiB and may be lower
under the selected offloading policy. These reservations are policy limits, not
measured consumption or universal minimum requirements. Failed image allocation
or admission is reported; no automatic generation retry is performed.

Text requests reserve their prompt plus allowed output, rounded to cache block
boundaries and including speculative lookahead. They do not each receive a fixed
share of KV memory. Drafter windows and execution workspace still have physical
costs determined by the maximum sequence count. Per-sequence recurrent state is
backed for the current sequence limit, which a resize can lower (see below).
A small global headroom remains for the driver and allocations outside the pool.

For agent workloads, count the entire rendered input: system instructions, tool
schemas, conversation history and the new user message. A useful sizing workload
is a 25–30k-token parent and roughly 8k-token children. These are workload
assumptions, not fixed per-worker slices. A 25k parent with 4k maximum output plus
eight 8k children with 2k maximum output requires about 109k shared tokens before
block rounding and speculative lookahead. An image-reduced pool may admit fewer
children even though the configured concurrency limit is twelve. Clients must
handle configured rejection-mode 429/Retry-After; default admission waits rather
than silently shortening context.

## Runtime engine API

The authenticated router also exposes `GET /capacity` without loading or swapping
models. It reports each configured text-capable or unknown model's state and, for
ready native LLMs, its maximum slots, running and waiting requests, conservative
free-slot estimate and available memory snapshot. Null fields mean unknown; an
unloaded model is not started for discovery. The estimate is not a reservation:
KV demand, queueing and router limits can still prevent admission, and models can
be mutually exclusive. There is no aggregate free-slot total. Router concurrency
429 responses carry `Retry-After: 1` (seconds).

Native models expose `GET /capacity`, including through the authenticated
router path `/upstream/<model>/capacity`. It reports the observation time,
admission policy, queue and sequence limits, in-flight requests, and, for text,
the runtime memory snapshot. Image generators report effective pixel and reference
limits and defaults. This is a snapshot, not a reservation: requests can arrive
or finish immediately afterward. Token admission also depends on the prompt,
requested output allowance, speculative lookahead and KV block rounding. A 429
can carry `Retry-After`; the reported retry value describes the native backend,
not necessarily a rejection made by another proxy.

In `memory`, `model_context_limit` is the configured model limit in tokens;
`context_limit` is the currently admitted per-request ceiling in tokens;
`kv_capacity_tokens` and `reserved_tokens` describe the shared runtime token
pool. `kv_max_tokens` and `kv_max_bytes` describe the startup virtual carve,
while `kv_committed_bytes` is physical backing; byte fields are bytes, not MiB.
`image_first_virtual_kv` indicates the image-first virtual-ceiling mode. The
image `max_pixels` is output area in pixels, and `max_refs` is a count. An
unavailable memory snapshot can instead contain an error; clients should retry.

The backend binds to loopback. `GET /admin/memory` reports supported status,
physical committed bytes, the startup maximum, current token capacity, current
context ceiling, outstanding token reservations, and whether admissions are draining.
It also reports `max_sequences` (the configured `--max-num-seqs`), `sequence_limit`
(sequences that may run now), `kv_fixed_bytes` (backing that holds no cache tokens at
the current limit) and `kv_min_bytes` (the smallest budget the engine can shrink to:
one sequence and its first cache blocks).
For an image-first launch, `image_first_virtual_kv: true` in the text profile adds
`--image-first-virtual-kv` to the generated command, and the engine reads the
existing image lease envelope from the shared lease state. On eligible single-device elastic
KV configurations, the engine reserves a larger virtual range while backing only
the initial physical budget. The `image_first_virtual_kv` memory field identifies
this mode; the supervisor adjusts its startup physical budget by the change in
image leases, capped at the virtual ceiling.
Growth still requires successful device mappings and does not reserve future free
VRAM. Unsupported configurations refuse this mode. Existing engines keep their
original startup ceiling and require a later reload to enlarge it.
`POST /admin/memory` accepts:

```json
{"kv_budget_mib": 6000, "max_context_tokens": 32768, "evict_idle": true, "drain": true,
 "min_context_tokens": 32768, "max_sequences": 4}
```

`min_context_tokens` and `max_sequences` are optional. With `kv_budget_mib` and no
`max_sequences`, the engine keeps the most sequences whose recurrent state still
leaves `min_context_tokens` of context inside the budget (one cache block when the
field is omitted), and lowers the sequence limit only as far as that requires. A
later, larger budget raises the limit again. `max_sequences` sets the limit
explicitly. The launcher sends `minimum_context_tokens` from `gpu-policy.json` as
`min_context_tokens` to engines that report `max_sequences`.

Both budgets can change without restarting the model. Omit `max_context_tokens`
to derive the largest context that fits the new capacity, bounded by the configured
model maximum. Changing only `max_context_tokens` leaves the shared KV token budget
unchanged. New request parsing and context metadata use the current ceiling; requests
already admitted retain their output contract.

A resize runs on the engine thread between GPU steps under the scheduler lock.
It preserves virtual addresses and layer strides. Full-attention cache tails are
unmapped at whole mapping granules, and so is the recurrent state of sequence slots
above the new sequence limit; windowed caches retain their capacity for all configured
workers. Requests beyond the limit wait as they do beyond `--max-num-seqs`. Growth
maps pages before raising allocation limits. Unsupported configurations fail closed: this implementation requires one
rank, elastic mappings, no expert borrowing from KV, and no host prefix tier.

Shrinking can evict cached prefixes (including their reusable draft snapshots),
but cannot release an active sequence's references or truncate its prompt.
Reservations, held blocks, or a running sequence whose state slot lies above the new
sequence limit return HTTP 409. With `drain`,
new text admissions wait by default while existing requests finish; the launcher
retries the resize up to its configured admission timeout. Failed image admission
cancels the drain. Opt-in rejection mode returns HTTP 429 with `Retry-After`
instead. Invalid/impossible requests remain errors. See the
[waiting contract](API_REFERENCES_AND_WAITING.md).

Memory controls require a direct loopback connection and reject proxy-forwarded
requests. The router's upstream ignore rule prevents an admin probe from loading an
unloaded model; that rule alone is not an access-control mechanism.

Growth is bounded by the initial virtual carve. If text starts while an image is
already resident, its startup ceiling may be smaller. Recovering capacity beyond
that ceiling requires a subsequent text-model reload. Runtime resizing never
relocates active KV or silently discards an active conversation.
