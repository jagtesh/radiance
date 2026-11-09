# Dynamic GPU budgets and text concurrency

Current workflow/profile reservation settings and the final twelve-agent
qualification are in [IMAGE_VRAM_BUDGETS.md](IMAGE_VRAM_BUDGETS.md). The historical
receipts below retain earlier policy and scheduler measurements.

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
The service reads `build/llama-swap/active.yaml`; generated model profiles live in
`build/llama-swap/modes/<mode>/c<N>/` (or `cauto` for policy defaults). Original shared profiles remain available.

## Memory contract

A text worker registers its initial maximum physical KV budget. An image worker
must acquire an explicit model-specific peak envelope before loading. The launcher
serializes admissions with a process-shared file lock and requests a smaller KV
budget from the resident text engine. It starts the image worker only after both
the engine confirms the physical budget and device telemetry shows adequate free
VRAM. Driver release can lag unmapping; the launcher waits for that release.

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
share of KV memory. Per-sequence recurrent state, drafter windows and execution
workspace still have physical costs determined by the maximum sequence count.
A small global headroom remains for the driver and allocations outside the pool.

For agent workloads, count the entire rendered input: system instructions, tool
schemas, conversation history and the new user message. A useful sizing workload
is a 25–30k-token parent and roughly 8k-token children. These are workload
assumptions, not fixed per-worker slices. A 25k parent with 4k maximum output plus
eight 8k children with 2k maximum output requires about 109k shared tokens before
block rounding and speculative lookahead. An image-reduced pool may admit fewer
children even though the configured concurrency limit is twelve. Clients must
honor 429/Retry-After; this implementation does not silently shorten their context.

## Runtime engine API

The backend binds to loopback. `GET /admin/memory` reports supported status,
physical committed bytes, the startup maximum, current token capacity, current
context ceiling, outstanding token reservations, and whether admissions are draining.
`POST /admin/memory` accepts:

```json
{"kv_budget_mib": 6000, "max_context_tokens": 32768, "evict_idle": true, "drain": true}
```

Both budgets can change without restarting the model. Omit `max_context_tokens`
to derive the largest context that fits the new capacity, bounded by the configured
model maximum. Changing only `max_context_tokens` leaves the shared KV token budget
unchanged. New request parsing and context metadata use the current ceiling; requests
already admitted retain their output contract.

A resize runs on the engine thread between GPU steps under the scheduler lock.
It preserves virtual addresses and layer strides. Full-attention cache tails are
unmapped at whole mapping granules; windowed caches and recurrent state retain their
capacity for all configured workers. Growth maps pages before raising allocation
limits. Unsupported configurations fail closed: this implementation requires one
rank, elastic mappings, no expert borrowing from KV, and no host prefix tier.

Shrinking can evict cached prefixes (including their reusable draft snapshots),
but cannot release an active sequence's references or truncate its prompt.
Reservations or held blocks that prevent a resize return HTTP 409. With `drain`,
new text admissions receive HTTP 429 while existing requests finish; the launcher
retries the resize up to its configured admission timeout. Failed image admission
cancels the drain. Ordinary shared-capacity exhaustion also returns HTTP 429 with
`Retry-After`; context overflow returns HTTP 400.

Memory controls require a direct loopback connection and reject proxy-forwarded
requests. The router's upstream ignore rule prevents an admin probe from loading an
unloaded model; that rule alone is not an access-control mechanism.

Growth is bounded by the initial virtual carve. If text starts while an image is
already resident, its startup ceiling may be smaller. Recovering capacity beyond
that ceiling requires a subsequent text-model reload. Runtime resizing never
relocates active KV or silently discards an active conversation.

## Validation receipts

`results/runtime-budget/` contains native and Python test logs, physical GPU resize
measurements, and streaming concurrency benchmarks. Benchmark throughput counts
committed output tokens, including reasoning, across complete simultaneous requests.
Per-stream decode rates use the backend's reported token timings. Prefill latency
and wall-clock aggregate throughput are reported separately.

The current workflow/profile policy and twelve-agent qualification are described in
[IMAGE_VRAM_BUDGETS.md](IMAGE_VRAM_BUDGETS.md). Image envelopes described below
are historical; current reservations use measured no-LoRA baselines plus headroom
and LoRA tensor allowances.

The current default is **12 concurrent text requests** per model, configured in
`gpu-policy.json`. The dynamic profiles also set `--busy-prefill-chunk 256` and
`--prefill-interleave 16` so long input processing yields to active decodes.
These are measured workload points, not a guarantee for arbitrary context lengths.

| Workload | Concurrency | Aggregate committed tok/s | Slowest stream decode tok/s |
| --- | ---: | ---: | ---: |
| Swift, short prompts | 8 | 589-611 | 74-78 |
| Swift, short prompts | 12 | 698-712 | 60-61 |
| Swift, short prompts | 16 | 748-789 | 48-51 |
| Swift, short prompts, 32-slot backend | 24 | 776 | 33 |
| Swift, short prompts, 32-slot backend | 32 | 887 | 28.5 |
| Swift, 1024 numbered background words | 8 | 236 | 49.9 |
| Swift, 1024 numbered background words | 12 | 263-264 | 40.6-45.0 |
| Swift, 1024 numbered background words | 16 | 269 | 28.7 |
| Qwen AMD, short prompts | 12 | 674 | 57.3 |
| Qwen AMD, 1024 numbered background words | 12 | 281 | 47.4 |

Each request generated exactly 512 committed output tokens. The longer prompts
contain about 4060 input tokens each. Higher concurrency can improve short-prompt
throughput, but 16 already breached the per-stream floor with longer prompts.
A subsequent exact-profile run exposed an early-starting stream at 25 tok/s
while other prompts were prefilling (`final-twelve-long-prompt.json`). Therefore
the concurrency limit alone was insufficient; the final deployment adds explicit
prefill/decode interleaving and is checked separately below.

Cache controls are verified in the serving code: `cache_prompt: false` bypasses
both scheduler prefix lookup and publication. Existing benchmark usage receipts
report zero cached prompt tokens, even where the original prompts shared text.
The revised benchmark uses distinct task domains and records each prompt hash,
actual inference input tokens and explicit zero-cache verification. Its context
entry parameters count multi-token synthetic entries, not complete prompt tokens.
Tool schemas are sent with `tool_choice: auto`; `none` strips them during native
request rendering. The tokenizer endpoint alone overestimated overhead in that
case, so superseded tool-disabled receipts are annotated and not used to qualify
the requested agent workload. Actual inference calibration with tools enabled
measured 25,191 parent input tokens and 7,950–8,431 child input tokens, including
system instructions and tools (`asymmetric-input-calibration.jsonl`). The final
parent/child benchmark delays the parent by ten seconds to exercise long prefill
while children are active.

The native memory/scheduler/server suites pass, including physical decommit/grow,
retaining active attention and recurrent-state bytes, preserving all workers'
window-cache capacity, eviction with active references, and shared admission.
The Python inference suite passes including real router fixture tests and the
new lease rollback, startup-race, control-busy retry and envelope-drift cases.

Live context tests returned 409 for an unsafe active-context reduction, 429 with
Retry-After while draining, then 200 for the reduced context and 400 for an
overlong prompt. The original request completed all 1536 output tokens. A separate
live resize released 1636 MiB of physical KV backing while an active generation
completed all 1536 output tokens, then restored its prior budget. Native model metadata reflected context changes. The router additionally overlays
the current context and input/output limits from a ready Radiance backend on its
public model listing, rather than retaining only the load-time context. Proxied admin mutation attempts returned 403.

Krea, Moss and Qwen Image completed bounded 512x512/four-step generations with
Swift resident; Krea also overlapped four text streams, all above 65 tok/s over
those runs. Changing image models changed the lease and cache budget. Moss unload
restored the full cache. Qwen Image used its conservative 9728 MiB envelope even
though the sampled image private resident peak was about 4.55 GiB at that small
resolution. This demonstrates admission safety at the tested point; it does not
establish a universal minimum image budget.

The reverse order, loading text with Qwen Image already resident, also passed.
As expected, that text process had a smaller initial carve. Normal final startup
loads text without images and begins with the full configured model context.

The early `concurrency-swift*.json` and `gpu-resize.json` receipts are explicitly
marked preliminary and excluded from final performance conclusions: the first
implementation also shrank the drafter window pool. The final implementation
preserves it; its benchmark files are `final-swift-concurrency.json`,
`swift-high-concurrency.json`, `swift-long-prompt-*.json`, and `qwen-*.json`.

Remaining limits: unlisted image/video workflows retain exclusive routing;
co-residency of multiple image workers with a text model is not enabled by this
matrix. Arbitrary high resolutions, LoRA stacks, full-window prefills and every
request mixture have not been qualified. Host prefix-tier and expert-loan
integration, multi-rank resizing, and moving an active cache above a lowered
boundary are not implemented. A held high block can require draining even when
aggregate live tokens would otherwise fit.

Krea Edit and Qwen Edit also passed 512x512/four-step edits under the final
twelve-slot configuration. Qwen Edit derives its size from the reference; an
initial request with an explicit size was rejected correctly and the corrected
request passed. Z-Image could not be qualified: its existing configuration expects
`qwen_3_4b.safetensors`, which is absent from the configured text encoder folder.
Its generation failed before diffusion, independently of KV budgeting. No model
files were downloaded, deleted, or substituted.

The final active-resize parity check generated 1024 tokens twice with greedy
sampling. Shrinking KV to 6000 MiB during the second request released 8312 MiB
of backing and produced exactly the same choices as the baseline. The public
router context and native context both became 68240 tokens, then both returned
to 262144 after growth. See `final-active-parity-and-public-context.json`.

The router's `make test-dev` and `make test-all` suites passed, including race
tests. The two new live-context tests also passed explicitly. `staticcheck` was
not installed; the upstream development target treats that check as optional.

The first tool-enabled asymmetric test (`final-tool-enabled-parent-children.json`)
used interleave 1. At eight total requests its slowest stream was 26.4 tok/s; at
twelve it was 17.9 tok/s. Both finished with zero cached tokens, but failed the
30 tok/s stream-speed target. These failures motivated increasing decode-only
interleaving; they must not be conflated with the earlier short-prompt results.

With interleave 4, twelve total requests and a 29,991-token parent still fell
to 27.4 tok/s on the slowest stream. The earlier policy therefore lowered the
default to eight total requests, including the parent. The initial eight-request
row in `final-interleave4-parent-children.json` raced router readiness and is
explicitly invalid; it is not performance evidence. Final default-profile results
are recorded separately in `final-eight-parent-children.json`.

The earlier eight-slot Swift profile, with interleave 4, passed twice:

| Parent input tokens | Child input tokens each | Total requests | Wall aggregate tok/s | Slowest decode tok/s | Parent TTFT |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 29,991 | 7,950–7,951 | 8 | 96.7 | 37.8 | 27.8 s |
| 36,592 | 8,912–8,913 | 8 | 89.4 | 42.7 | 30.5 s |

Each request produced 512 committed output tokens, with zero cached input tokens.
The child TTFT maxima were 19.2 and 19.8 seconds; the largest observed inter-chunk
gaps were 0.60 and 0.23 seconds. These cold-prefill wall throughput numbers are
not comparable to short-prompt decode throughput. The second synthetic dataset
rendered longer than the initial target; actual usage is retained rather than
relabeling it as 30k/8k. This validates the measured mixtures, not a universal
30 tok/s guarantee or automated online throughput tuning.

Qwen AMD also passed the exact eight-slot/interleave-4 configuration with the
29,991-token parent and 7,950–7,951-token children: 93.7 wall aggregate tok/s,
39.1 tok/s slowest decode, every request complete and zero cached tokens. See
`final-eight-qwen-parent-children.json`. The earlier validation used shared mode with
eight total text requests; Swift is warm and both MCP listener health endpoints
are restored. `final-deployment.json` records live service state and binary hashes.
