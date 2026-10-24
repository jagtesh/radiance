# llama-swap integration plan and progress

llama-swap is the sole public model router and owner of inference service
lifecycles. Each Radiance or ComfyUI service owns its configuration, admission,
queue, cancellation and execution. There is no additional gateway, shared
request queue, or GPU mode controller.

## Architecture and boundaries

```text
clients -> llama-swap
             -> radiance-swift (Radiance process and native scheduler)
             -> comfy-qwen-image (HTTP service + private ComfyUI engine)
             -> comfy-qwen-edit  (HTTP service + private ComfyUI engine)
             -> comfy-flux2     (HTTP service + private ComfyUI engine)
             -> comfy-krea2     (HTTP service + private ComfyUI engine)
             -> comfy-kroma     (HTTP service + private ComfyUI engine)
             -> comfy-moss      (HTTP service + private ComfyUI engine)
```

| Owner | Responsibility |
|---|---|
| llama-swap | Model catalog/aliases, dispatch, service readiness, process startup/shutdown and permitted coexistence |
| Radiance | Native queue/scheduler, generation, context/KV allocation, cancellation and cache |
| Per-model ComfyUI service | Bounded queue, one registered workflow, synchronous completion, cancellation, private engine lifecycle and result encoding |
| Configuration files | Engine commands, model/context/memory settings, workflows and queue/time limits |
| systemd | Supervise llama-swap; do not independently start its inference children |

The initial policy is exclusive swapping across all services. Shared operation
is a later configuration change after peak-memory validation. Idle unloading is
disabled. Neither policy preserves KV across a backend stop or router reload.
The public API is OpenAI-compatible HTTP. Existing image MCP URLs are legacy
interfaces, not transparently replaced by an OpenAI endpoint.

Each ComfyUI entry owns a private engine. Two workflow names against the old
shared engine would not provide independently unloadable services. Responses
remain pending through GPU completion and media retrieval. Queued requests that
disconnect never submit work; active cancellation interrupts only that service's
private engine. An ambiguous submission is never retried automatically.

## Configuration and lifecycle contract

Keep operator settings in versioned files under `deploy/llama-swap/`. Launchers
translate those files into engine arguments; operators do not edit Python code
or environment variables to tune queue and memory settings. Environment entries
inside a launch profile are backend implementation details.

Readiness means both the service and its engine are ready. Graceful termination
stops admission and all owned children; forced termination must also release the
private engine. No launcher calls `inference-switch` or starts systemd backends.
llama-swap config watching remains off: v266 reload retires its routers and can
stop their processes. Admin/UI operations stay on the trusted local interface.

## Milestones

| ID | Work | Status | Evidence |
|---|---|---|---|
| M1 | Save architecture, checklist and correct operating-guide findings | Complete | Commit `2877713` |
| M2 | Pin/install upstream llama-swap and validate routing configuration | Complete | v266 / c099777; SHA-256 verified; 7 model config validates |
| M3 | Config-driven Radiance entry and exclusive swap policy | Complete | All seven profiles pass `--check`; Radiance native queue bound 5 |
| M4 | Implement private-engine ComfyUI model services with local queue | Complete | 10 CPU/mock tests pass; real GPU checks remain M6 |
| M5 | End-to-end routing/lifecycle checks against mock services | Complete | 12 tests pass including real v266 routing, alias reuse, draining and child replacement |
| M6 | Host deployment, real readiness, Radiance/image inference and swaps | In progress | Host cutover applied; real Flux2 and Radiance chat pass; all-model default suite running |
| M7 | Document endpoints, tuning, rollback and unresolved limitations | Pending | Final verification and commits |

Update this table at every milestone. Commit tested increments; record command
results and remaining checks below. Do not label a mock test as GPU validation.

## Acceptance checks

- One service owner per inference process; old services cannot auto-start beside
  llama-swap after cutover.
- All model IDs resolve; aliases share the same service rather than spawn copies.
- Readiness waits for the actual engine, not merely a Python listener.
- ComfyUI returns completed image bytes through `/v1/images/generations` and
  supports the configured editing workflow through `/v1/images/edits`.
- Queue saturation returns 429; queue expiry does not submit a job.
- Disconnect/cancellation and timeout do not leave GPU work executing invisibly.
- No automatic retry after an uncertain ComfyUI submission.
- Switching waits for active inference and cleans up the previous process tree.
- A representative image request and Radiance request pass through llama-swap.
- Rollback restores configuration/service ownership, with explicit cache loss.

## Session log

- 2026-10-24: User authorized stopping the inference stack for migration,
  superseding the earlier no-stop instruction. Stop requested for Lucebox,
  both Radiance units, ComfyUI and the legacy vLLM services. Existing image API
  containers will also be stopped. No cache-preserving handoff is claimed.

## Upstream references

- [Pinned v266 configuration](https://github.com/mostlygeek/llama-swap/blob/v266/docs/config.example.yaml)
- [Router reload](https://github.com/mostlygeek/llama-swap/blob/v266/llama-swap.go#L292)
- [Groups and matrix](https://github.com/mostlygeek/llama-swap/blob/v266/docs/kb/guides/routing/groups-and-matrix.md)

- 2026-10-24: Legacy inference units and all four image/API/proxy containers
  stopped with user authorization. Downloaded v266 (c099777), verified archive
  SHA-256 `7daa0170f997c1e60ebc749e8cb13f4ae9966fd73e9d5fca334770dcce5c4ab5`.
  Installed isolated Python runtime. Configuration validation reports seven
  models; all seven profiles pass launch-only checks. Ten tests passed with
  fake private engines: synchronous completion, bounded queue/expiry, edit
  upload, active disconnect, timeout interrupt, uncertain submission without
  retry, dead-engine readiness, invalid parameters, and shutdown/reaping.

- 2026-10-24: `2877713` records boundaries; `ffae394` records the previously
  tested context/cache prerequisite; `1df8f94` implements file-driven services.
  Full 12-test suite passed through the pinned upstream binary. In particular,
  an incompatible request waits while image generation remains active, and
  switching reaps the previous private engine. All legacy inference units and
  image containers were verified inactive before production cutover.

- 2026-10-24: Cutover installed/enabled `llama-swap.service`; legacy units are
  disabled/stopped and the four legacy containers remain stopped. Rollback
  inventory: `build/llama-swap/rollback/20261024T045543Z`.
  First live Flux2 image passed (35.642 s including cold start). Radiance first
  refused a default max-n=8 against queue bound=5; explicitly configured max-n=1
  and added configuration regression coverage. Real Radiance chat then returned
  OK (24.506 s including cold start). Evidence:
  `build/llama-swap/smoke/20261024T045718Z/results.json`.
  Expanded 16-test suite passes, including failed-interrupt cleanup, queued
  disconnect, forced parent death and the Radiance queue/choice constraint.
