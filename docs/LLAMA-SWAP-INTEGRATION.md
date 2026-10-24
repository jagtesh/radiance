# llama-swap integration plan and progress

llama-swap is the sole public model router and owner of inference service
lifecycles. Radiance and Python image/video workflow services are sibling
backends; each owns its inference admission, queue, cancellation and execution.
The initial ComfyUI-backed deployment is retained below as migration history;
the current media catalog uses explicit Python workflows and private workers.

## Architecture and boundaries

```text
clients -> llama-swap (routing/aliases, readiness, process residency)
           |-- LLM -> Radiance inference server
           |           `-- native admission queue/scheduler, generation, KV cache
           `-- Image/video -> Python workflow service
                              `-- bounded queue/deadlines -> private worker
                                  -> workflow -> model engine
                                      -> shared inference libraries/kernels
                                      -> local or remote Mac encoders
```

| Owner | Responsibility |
|---|---|
| llama-swap | Model catalog/aliases, proxy admission limits, dispatch, readiness, process startup/shutdown and permitted coexistence |
| Radiance | Native LLM admission queue/scheduler, generation, context/KV allocation, cancellation and in-memory KV cache |
| Image/video workflow service | Bounded inference queue, deadlines/cancellation, private PyTorch worker lifecycle and result encoding |
| Python workflow / model engine | Explicit composition of inference steps / reusable model operations |
| Configuration files | Backend launch/context/memory settings, workflow module selection and queue/time limits |
| systemd | Supervise llama-swap and descendants; do not independently start inference children |

The Radiance launcher translates its profile into native server arguments and
uses `exec`. It introduces neither the media workflow layer nor an additional
LLM queue. Router proxy admission and backend inference queuing are separate.

The current policy uses matrix routing: Radiance plus one selected light image
backend, or multiple light image backends without Radiance. Heavy workflows run
alone. See [allowed sets, manual controls and measured limits](COEXISTENCE.md). Idle unloading is disabled. Radiance owns its
KV cache inside its process; unloading/stopping that backend destroys the cache.
Router reload may retire backends, so a router that stays running does not itself
preserve KV. Persistent restoration/cache-preserving redeploy remains unvalidated.

Each current media entry owns a private PyTorch worker, with its own queue and
cancellation boundary. The initial ComfyUI services instead owned private ComfyUI
engines; that catalog remains available for rollback. Current implementation and
validation details are in [Python workflows](PYTORCH-WORKFLOWS.md), and public API
and configuration details are in [the operator runbook](../deploy/llama-swap/README.md).
Both LTX encoders remain local; their Mac migration is explicitly paused.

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
| M6 | Host deployment, real readiness, Radiance/image inference and swaps | Complete | All seven live services pass; final ownership and cache checks recorded below |
| M7 | Document endpoints, tuning, rollback and unresolved limitations | Complete | Operator runbook and durable validation summary saved |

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

## Completed deployment validation

All seven services passed actual GPU inference through llama-swap with image
workflow defaults: Flux2 17.733 s, Qwen generation 54.283 s, Qwen editing
28.537 s, Krea2 66.530 s, Kroma 42.777 s, Moss 47.962 s, and Radiance chat
27.644 s. These are individual smoke-test wall times including loading/switching,
not performance benchmarks. All six PNG outputs pass Pillow verification and
have their expected dimensions (1024 square, Krea2 768 square, edit 512 square).

Native Radiance reports a 262144-token context and exactly 262144 attention-cache
tokens (16384 blocks, 8 GiB attention cache; about 8.31 GiB total KV groups).
A full-window prefill was not run. Repeating a 3538-token prompt through the
`swift-abliterated` alias reused 3520 prompt tokens. Short prompts below the
2048-token recurrent-checkpoint interval initially showed zero reuse; the longer
check crossed the checkpoint boundary. Streaming returned five events, a terminal
finish reason and `[DONE]`, with content `1, 2, 3, 4, 5`.

Final process verification found only llama-swap and one native Radiance child
in its systemd control group. No private ComfyUI child remains. The seven legacy
inference units are inactive and disabled; llama-swap is enabled and active.
`systemd-analyze verify` passes. The rollback unit inventory exists; executing a
full legacy rollback was not part of validation.

Durable summary: [validation JSON](llama-swap-validation.json). Full local
artifacts: `build/llama-swap/smoke/20261024T045811Z/` (`results.json`,
`extended.json`, `ownership.json`, and six PNGs).

## Explicit follow-ups outside this initial deployment

- [ ] Add more Radiance entries when additional Radiance checkpoints are available.
- [x] Implement legacy full-profile/video workflow logic in the Python stack;
  track real validation in the follow-on migration document.
- [ ] Adapt legacy image MCP clients if that protocol is still needed; it is not
  transparently provided by the OpenAI/media endpoints.
- [ ] Validate peak memory before allowing simultaneous LLM/image residency.
- [ ] Validate hybrid KV persistence/restoration before offering cache-preserving
  restarts. Ordinary exclusive swaps intentionally release the old backend.
- [ ] Exercise the documented legacy rollback in a separate maintenance window.

The legacy Lucebox GGUF model catalog is retained on disk for rollback, not
silently mapped to different Radiance weights. Current API, configuration and
recovery instructions are in [the operator runbook](../deploy/llama-swap/README.md).


## Python workflow migration

The follow-on migration is documented in [Python workflows](PYTORCH-WORKFLOWS.md).
llama-swap remains the top-level router. Its approved idle SIGHUP activated 17
Python workflow services plus Radiance without changing PID 1937735. Existing
image IDs remain aliases. Model-specific engines sit below explicit Python
workflows; no JSON recipe interpreter or Comfy server is involved. The prior
Comfy catalog remains `deploy/llama-swap/config.comfyui.yaml` for rollback.
Three archived variants whose original weights were deleted are implemented but
disabled. Native camera and video validation status is tracked in the follow-on
document rather than inferred from the original six-image deployment checks.
