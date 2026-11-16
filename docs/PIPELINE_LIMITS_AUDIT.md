# Pipeline limits audit — 2026-11-10

The Python MCP and llama-swap references below are historical. Both were retired;
see [MCP.md](MCP.md) for the Rust MCP implementation and [MANAGER.md](MANAGER.md)
for the current serving architecture.

This is a read-only inspection of deployment, router, inference-service, image MCP and available server-side client files, with the subsequently clarified reminder policy recorded below. Only audit documents were edited by the reviewers of this material. No profile/source changes, model load/unload, restart, GPU requests, credential reads or private-prompt reads were performed by these reviewers. Engine internals and the broad numeric inventory are covered by the parallel audit.

## Evidence and active-state boundary

`/etc/systemd/system/llama-swap.service:12` and the repository unit `deploy/llama-swap/llama-swap.service:12` select **`runtime/llama-swap/active.yaml`**, with `-watch-config=false`. The installed MCP unit selects `python -m mcp_adapter --config deploy/mcp/config.json`. Systemd's bus was unavailable inside the initial review sandbox, so that read-only inspection did not establish actual process state. A profile in the active catalog is an available launch configuration, not evidence its model is resident. The original table entries explicitly marked pre-change preserve the inspected 2,048-token policy as historical evidence. The parent task subsequently rebuilt, deployed and restarted the server; the live Swift values and request receipts below supersede those historical normal-chat output defaults.

Staged router source referenced below is `work/llama-swap-next/f803258d1c53-930e148e9392/`, matching `deploy/llama-swap/build.json`'s source revision and patch fingerprint. This reviewer did not re-hash the running executable. All line references are source locations at inspection time; concurrent source changes can move them.

Classification: **C** = configurable policy/default; **H** = hard-coded policy with no exposed config at that location; **S** = structural/protocol/model constraint. A configurable value may still be arbitrary: being configurable does not establish that it was measured or justified. Caps that reject requests, admission limits, truncation and scheduling tunables have different effects.

## Main findings

The implemented normal-chat policy is **no deployment-imposed output or reasoning-token cap**. One reminder is inserted after **8,000 reasoning tokens**; if reasoning is still open **1,000 tokens** later the engine forces the reasoning-close marker (changed 2026-11-13: the repeating, never-closing reminder made Swift loop). Both thresholds are configurable and the response itself is not terminated. The restarted Swift server's [`server-info.json`](../results/unbounded-reasoning-20261110/server-info.json) confirms output default/cap and thinking budget all `null`, reminders enabled, and cadence 8,000/1,000. Explicit caller limits, real model context and memory safety remain independent constraints.

Live receipts are saved in [`results/unbounded-reasoning-20261110/`](../results/unbounded-reasoning-20261110/). The uncapped warmup returned `READY` with a natural `stop`; another uncapped response generated **3,631 tokens**, exceeding the former 2,048 default and stopping naturally. A 32/96 short-cadence override produced **11 reminders**, continued reasoning and honored its explicit **1,024-token** client limit with `length`. This validates continuation and client-bound behavior; it does not claim frequent reminders improve answer quality or that all other catalog models were loaded and tested.

**Concurrency remains bounded by reservation:** uncapped/auto output resolves to remaining context. Runtime admission reserves prompt plus the full possible output plus speculative lookahead for each unfinished request. Concurrent uncapped calls can therefore receive a capacity refusal/429 even when their eventual answers would have been brief. This conservative reservation policy remains intact; explicitly bounded parallel requests can use smaller reservations. See the [engine audit](ENGINE_LIMITS_AUDIT.md) and the parent task's parallel-test receipts for the distinction between configuration, physical capacity and measured concurrency.

1. The pre-change active generated Swift/Qwen profiles contained `--default-max-tokens 2048`. This was an omitted-output-budget default, not the batching value also named2048. It has been replaced with `auto` in the migrated profiles and confirmed absent as a fixed cap on the restarted Swift server. No additional fixed normal-chat output/reasoning-token cap was found in the router, inference-service or image MCP path. Numeric engine budget semantics are documented in the engine audit; `reasoning-effort=medium` is not itself evidence of a fixed token count.
2. Another genuine generated-text limit exists: optional **LTX video prompt expansion uses `max_length=600` and `thinking=False`**. This is auxiliary video prompt generation, not normal conversation output.
3. There are real tool-result limits in the router's own **documentation/source-code MCP**:16KiB text results,64KiB request body, and per-search/read limits. These are distinct from the image MCP adapter. The image adapter's16MiB inline budget omits oversized image content while preserving artifact links; its1024-character slice truncates backend **error detail**, not ordinary successful text replies.
4. `deploy/llama-swap/config.yaml` is a template, not the service-selected active configuration. Generated mode rendering removes template `filters` for Swift/Qwen. The template's critic aliases set `request_class=critic`; the alias suffix `-2k` does not itself set `max_tokens=2048`. There is no active `setParamsByID` output override in the inspected active.yaml.
5. Current remote OpenCode output/reasoning limits remain **not verified**. The server's available OpenCode logs/storage are dated2025 and no current user configuration was found. Installed SDK types describe numeric `limit.context`/`limit.output`, but supply no current numeric values. No current-client claim is inferred from obsolete logs, stored sessions or SDK declarations.

## Router and generated text deployment

| Source path:line | Value | Scope / purpose | Class / assessment | Active status at inspection |
|---|---|---|---|---|
| `deploy/llama-swap/llama-swap.service:12` | `-config runtime/llama-swap/active.yaml`, `-watch-config=false` | Router launch; on-disk edits do not automatically update process config | C; operational lifecycle | Installed unit agrees; actual PID argv not independently verified here |
| `runtime/llama-swap/active.yaml:13` | `maxRequestBodyMB:40` =40MiB | Request-body rejection limit, not output budget | C; resource policy | Active-file setting; staged router `internal/config/config.go:280` converts with `<<20` |
| `runtime/llama-swap/active.yaml:8` |600s | Backend health/startup waiting | C; timeout, not generation-token budget | Active-file setting |
| `runtime/llama-swap/active.yaml:10` | `globalTTL:0`; per-model `ttl:0` | Model residency expiry policy | C; zero disables normal idle expiry, not output truncation | Active-file setting |
| `runtime/llama-swap/active.yaml:11` |30s unload timeout | Model stop lifecycle | C | Active-file setting; service stop timeout60s at unit:15 |
| `runtime/llama-swap/active.yaml:262` / `:272` |12 text concurrency | Router admission for Qwen/Swift | C; operational policy | Generated shared/cauto configuration; other catalog entries commonly32 |
| `runtime/llama-swap/active.yaml:309` | One of Swift/Qwen with one of six compatible image workflows | Outer residency compatibility matrix | C; constrains coexistence before dynamic VRAM admission | Active-file setting; other workflows use exclusive/orphan route |
| `runtime/llama-swap/active.yaml:306` | Text eviction cost100 | Residency preference; not a capacity guarantee | C | Active-file setting |
| `runtime/llama-swap/modes/shared/cauto/radiance-swift.json:18` (Qwen equivalent) | Context262144 | Requested per-engine model/context ceiling; effective runtime capacity may shrink with KV budget | C within model/device constraints | Selected by active.yaml:254/:265; configured, not a guarantee262144 fits every request |
| Same generated profile`:24` |12 sequences | Backend concurrency ceiling | C | Generated to match router12 |
| Same generated profile`:26` |2048 batched tokens | Per-iteration/prefill batching work | C; performance tunable, **not total output cap** | Active generated profile |
| Same generated profile`:28` | `max-n:1` | One completion choice per request | C; API restriction | Active generated profile |
| Same generated profile`:30` |24 queued requests | Backend queue bound | C; generated as max(16,2×concurrency) | Active generated profile; deploy dynamic templates specify16 and are overwritten by renderer |
| Same generated profile`:32` | `reasoning-effort:medium` | Reasoning default | C; numeric budget, if any, comes from engine implementation | Active generated profile |
| Same generated profile`:34` / `:36` |8 checkpoints, interval2048 | Saved prefix/checkpoint policy | C; cache/memory/performance, not answer-length cap | Active generated profile |
| Same generated profile`:38` | Prefix-cache TTL0 | Cache retention default | C | Active generated profile |
| Same generated profile`:40` | Strict tool level `function` | Tool grammar scope | C; correctness/decoding control | Active generated profile |
| Same generated profile`:42` / `:44` | Critic concurrency0, queue depth8 | Reserved critic lane disabled; latent queue setting | C | Active generated profile; queue depth has no lane effect while concurrency0 |
| Same generated profile`:46` | Default max tokens2048 | Omitted request output default | C; **arbitrary answer-length default targeted by parent change** | Pre-change configured value, not final post-restart state |
| `results/unbounded-reasoning-20261110/server-info.json` / `profile-policy.json` | Output default auto (`null` at API); output cap `null`; thinking budget `null` | Use available model context for output, counting reasoning and final text together | C; removes arbitrary deployment token ceiling while honoring explicit caller and physical constraints | Live Swift verified; migrated other profiles selected on next load |
| Same receipt; `core/config.cpp:966` / `:967` | Reminder after 8,000 reasoning tokens; repeat every 1,000 additional reasoning tokens | `--thinking-wrapup-start`, `--thinking-wrapup-interval`; request fields use underscores | C; reminder cadence only, **never forced closure or a token cap** | Live Swift enabled; both configurable |
| Same generated profile`:48` / `:50` | Busy prefill chunk256, interleave16 | Decode/prefill fairness scheduling | C; performance policy | Active generated profile |
| Same generated profile`:52` / `:54` / `:56` / `:58` | Speculative15; ngram-first off; ngram max0; fixed draft window | Draft route/lookahead | C; not committed-answer token limit | Active generated profile |
| Same generated profile`:20` | Headroom1024MiB; FP8 KV at`:22` | Memory reservation/cache precision | C; physical safety/capacity policy | Dynamic startup can increase headroom for image envelopes |
| `deploy/llama-swap/profiles/radiance-glimmer.json:16` | Context0; headroom4096MiB; sequence1; queue5; reasoning high | Separate Glimmer catalog launch profile | C; zero-context semantics belong to engine auto sizing | Catalog-configured at active.yaml:238 onward; no explicit `--default-max-tokens` in this profile, so engine fallback still matters |
| `scripts/inference-mode.py:16` / `:28` | Allowed text concurrency1..32 | Renderer validation | H policy boundary; not hardware-derived here | Applies when generating modes, not a request-time clamp |
| `scripts/inference-mode.py:33` | Queue=max(16,2×concurrency) | Generated backend backlog | H formula; configurable indirectly through concurrency | Explains active24 versus template16 |
| `scripts/inference-mode.py:35` | Removes text model filters | Prevent template critic filters carrying into generated mode | H renderer behavior | Active generated text entries have no filters |
| `deploy/llama-swap/config.yaml:262` / `:276` | Critic-alias `request_class:critic` | Template per-ID rewrite | C; **does not set a numeric output cap** | Template/alternative mode only; absent in inspected active text config |

Router filter semantics in staged `internal/server/filters.go:127` are model rewrite → stripParams → setParams → setParamsByID. Normal set keys overwrite; a `?` suffix makes a key set-if-undefined (`:148`). Thus a future hard-coded `max_tokens` filter could override a caller, while `max_tokens?` would only supply a missing value. Neither output override is configured in the inspected active text routes.

### Advertised capability limits versus client-enforced limits

| Source path:line, under staged router root | Value / calculation | Scope / purpose | Class | Evidence boundary |
|---|---|---|---|---|
| `internal/capcompat/radiance.go:21` | Reads server `max_model_len`, `max_num_seqs`, `max_tokens_cap` | Backend capability discovery | S metadata mapping | Source verified; current numeric endpoint response not fetched by this reviewer |
| Same file`:81` | Maximum input/output initially context−1 | At least one token for the opposite side of shared context | S shared-context accounting | Metadata describes a shared window, not simultaneous full input+output capacity |
| Same file`:84` | Nonpositive output cap →nil | “No fixed cap” normalization | S interpretation | Does not manufacture2048 from an omitted default |
| Same file`:88` | Advertised output=min(context−1,positive backend cap) | Capability limit clients may use | S mapping of backend policy | No separate fixed2048 metadata cap found here |
| `internal/server/runtime_context.go:28` / `:47` |300ms current-context probe; refresh context/input/output with positive cap preserved | Dynamic KV capacity discovery for running models | H probe timeout; S budget math | On probe failure old metadata remains; must inspect actual endpoint for freshness |
| `/root/.config/opencode/node_modules/@opencode-ai/sdk/dist/gen/types.gen.d.ts:392` | `limit.context:number`, `limit.output:number` | Installed client's configuration type | S schema only | No numeric configured values;2025 installation is not current remote-client evidence |

## Dynamic GPU/image admission

| Source path:line | Value | Scope / purpose | Class / assessment | Active / alternative |
|---|---|---|---|---|
| `deploy/llama-swap/gpu-policy.json:4` / `:5` | Safety512MiB; minimum KV1024MiB | Reject image reservation that would consume text safety floor | C; resource policy | Referenced by generated Swift/Qwen and compatible images |
| Same file`:6` |120s admission timeout | Wait for KV shrink/drain to admit image | C; can bound image launch wait | Active policy |
| Same file`:7` | Swift12/Qwen12 | Renderer text concurrency defaults | C | Active policy |
| `inference_service/dynamic_budget.py:147` | target=min(maxKV,maxKV+initialImages−currentImages) | Share KV backing with image envelopes | S accounting formula using configured envelope inputs | Active dynamic path |
| Same file`:148` / `:150` | Minimum KV check; evict idle iff committed>target; drain=wait | Fail closed; only confirmed backing funds admission | S safety logic | Active dynamic path; can return admission refusal rather than truncate reply |
| Same file`:50` / `:53` |30s memory RPC retry/deadline and socket timeout;20ms busy retry | Admin-control coordination | H operational timeout | Active dynamic path; individual network calls can consume timeout, not strict120s total wall time |
| Same file`:114` |10s free-memory confirmation,50ms poll | Wait for physical memory after shrink | H operational timeout | Active dynamic path |
| Same file`:174` | At most one text model GPU lease | Prevent competing text owners | H policy / GPU ownership invariant | Active dynamic lease path |
| Same file`:179` | Reject image admission during text startup | Avoid unsafe simultaneous initialization | H policy | Active dynamic path |
| Same file`:231` / `:247` |600s text readiness,200ms poll;60s terminate wait | Text launcher lifecycle | H timeout | Active dynamic path |
| `inference_service/image_budget.py:69` | Reject pixels above largest configured measurement tier | Envelope qualification, beyond workflow parser dimensions | C tier policy; not proof every tier is validated beyond recorded baseline status | Active for tiered policy entries |
| Same file`:94` / `:100` | LoRA extra headroom default512MiB; workflow headroom default1536MiB | Conservative reserve beyond baseline/tensors | C with defaults | Active policy can override these defaults |
| Same file`:108` / `:113` | Allocator≤reservation−512MiB | Leave non-Torch/driver allocation margin | H512MiB margin; C allocator override within it | Active budgeting logic |
| `deploy/llama-swap/gpu-policy.json:13` | Kreation baseline2920MiB, headroom1536MiB, allocator cap5120MiB, size tiers at`:21` | Example concrete reservation inputs | C; baseline explicitly labelled sampled/provisional | Active policy entry, not an engine output-token cap; full per-workflow values belong to broad inventory |
| `inference_service/torch_runtime.py:54` | Torch fraction=min(1,configuredGiB/deviceGiB) | Apply allocator ceiling | C-driven enforcement | Dynamic worker selects cap before GPU inference |
| `inference_service/config.py:75` / `:86` | RAM admission default0GiB; OOM score default500, allowed0..1000 | Host/cgroup RAM qualification and OOM preference | C | Worker profiles may override; not response limits |

## Image/video inference API constraints and deadlines

| Source path:line | Value | Scope / purpose | Class / assessment | Active / alternative |
|---|---|---|---|---|
| `inference_service/common.py:16` | Pending≤1+max_waiting; one execution lock at`:24` | One active GPU job plus bounded waiting queue per model | C waiting count; H serial execution | Used by active PyTorch services and legacy Comfy adapter |
| `deploy/llama-swap/profiles/pytorch-qwen-image.json:50` (queue block) | max_waiting4; wait120s; execute900s; cancel15s; body15s | Typical image queue/deadline values | C | Referenced active catalog; generated profile preserves queue fields |
| `deploy/llama-swap/profiles/pytorch-krea2-anygles.json:51` | Execute1800s, other queue fields4/120/15/15 | Longer camera jobs | C | Active catalog entry |
| `deploy/llama-swap/profiles/pytorch-ltx-text-video.json:27` | Queue4; wait120s; execute3600s; cancel15s; body15s; startup300s | Video generation deadline | C | Active catalog; image-video has corresponding policy |
| `inference_service/common.py:21` / `:34` | Body and execution timers run separately from queue timer | Request phases | C values; H phase behavior | Timeout is504; queue-full/wait expiry429, not a partial text answer |
| Same file`:38` | Keep execution slot until cleanup settles | GPU cancellation safety | S ownership invariant | PyTorch abort kills private tensor worker (`pytorch.py:162`) |
| Same file`:59` | Retry-After5s for429 | Client retry hint | H policy | Active API error middleware |
| `inference_service/pytorch.py:21` |48MiB worker output line stream limit | Bound Python worker result framing | H resource policy | Active PyTorch transport; distinct from MCP128MiB HTTP response cap |
| Same file`:247` / `:227` |128KiB JSON/non-image form fields | Request memory guard | H resource policy | Active APIs; router40MiB does not bypass this stricter downstream limit |
| Same file`:220` / `:316` |32MiB+128KiB multipart/application total | Image plus metadata envelope | H resource policy | Active PyTorch adapter |
| `inference_service/image_requests.py:8` |32MiB image | Input transfer validation | H resource policy | Shared image contract |
| Same file`:43` / `:45` / `:47` | n=1; format=b64_json; quality auto/standard | Supported API subset | H supported-feature policy | Active PyTorch image workflows |
| Same file`:50` | Prompt≤20000 characters | Prompt input rejection | H arbitrary text-size policy, not token/model context length | Active image/video requests |
| Same file`:53` | Seed0..2^53−1 | Exact JSON-number-compatible seed | S protocol interoperability choice | Active image/video and MCP contract |
| Same file`:63` / `:34` | Dimensions64..1536 default; multiple16; workflow max_pixels | Resolution qualification | H defaults + workflow-configured constants | Image workflows mostly1536²; Kreation1024² at `workflows/kreation.py:10`; Krea edit multiple8 at `workflows/krea2_edit.py:14` |
| Same file`:66` | Steps1..100 | Sampling work bound | H policy; arbitrary maximum, workflow default varies | Active image requests; defaults typically4/8/10/12/25/30 |
| `inference_service/video_requests.py:24` / `:26` / `:31` | Duration1..10s; fixed24fps; max1280×768 pixels; max dimension1280; multiple64 | Qualified video contract | H workflow/model policy; divisibility structural | Active LTX workflows; user steps rejected in favor of fixed two-stage schedule |
| `inference_service/models/ltx2_5.py:64` + `text_generation.py:10` | `max_length=600`, thinking=False | Optional local LTX prompt expansion | H **auxiliary text generation cap** | Active code, invoked only with expand_prompt=true; not normal chat |
| `inference_service/workflows/spaceship.py:35` | expand_prompt=true →503 unavailable | Separate image prompt-expansion feature disabled | H feature availability | No arbitrary output truncation; call is rejected |
| `inference_service/camera_requests.py:22` | yaw−180..180; elevation−90..90; distance0.1..3; size must auto | Camera controls/derived canvas | H workflow policy | Active camera parser |
| `inference_service/torch_runtime.py:61` / `mac_aux.py:17` |120s remote text encode;300s grounded encode | Auxiliary Mac conditioning RPC | H defaults | Active workflow-dependent code, not chat generation timeouts |
| `inference_service/mac_aux.py:51` |256MiB VAE response; stop30s then terminate10s at`:86` | Binary tensor transport / lifecycle | H resource/time policy | Mac-VAE workflows only |
| `inference_service/comfy.py:203` | Legacy Comfy dimensions16..4096 multiple8 | Legacy alternate workflow adapter | H policy + structural divisibility | **Not the active PyTorch parser**; old recipe profiles alone do not prove residency |
| Same file`:243` | Backend workflow error text slice2000 characters | Diagnostic truncation | H | Legacy Comfy error path only |

## Image MCP adapter and router documentation MCP

| Source path:line | Value | Scope / purpose | Class / assessment | Active / alternative |
|---|---|---|---|---|
| `deploy/mcp/config.json:11` | wait_seconds180 | Tool waits then returns pending; underlying job shielded | C; **not a job cancellation deadline** | Installed MCP unit selects this config; `runner.py:145` uses shield |
| Same file`:12` + `mcp_adapter/runner.py:36` | HTTP timeout3700s, connect10s | Adapter-to-inference HTTP phases | C overall HTTPX timeout setting; H connect override | HTTPX phase/inactivity semantics; not proof of total3700s wall-clock cap |
| Same config`:13` | max_active_jobs16 | Shared runner active tasks across both listeners | C | Active-file setting |
| Same config`:14` + runner`:169` |128MiB accumulated backend response | Reject oversized base64 media JSON response | C; fails result, does not truncate successful textual answer | Active-file setting |
| `mcp_adapter/server.py:108` |16MiB cumulative raw inline image bytes | Omit oversized/over-budget inline images; preserve downloadable originals and URLs | H output-presentation policy | Active image MCP; base64 JSON wire size can exceed raw budget |
| `mcp_adapter/runner.py:194` | Error detail first1024 characters | Bound backend HTTP error diagnostic | H **text truncation, error-only** | Successful results not sliced here |
| `mcp_adapter/http.py:94` |48MiB MCP request body | JSON/base64 upload transport guard | H | Active adapter; binary upload routes separately enforce32MiB |
| `mcp_adapter/inputs.py:9` / `:28` |32MiB decoded image; base64≤4×ceil(bytes/3) | Literal image-input transfer | H resource guard | Active compatibility upload path |
| Same file`:54` | Image reference≤256 characters | Bounded filename/artifact reference | H policy + path-safety validation | Active MCP input references |
| `mcp_adapter/runner.py:97` / `:98` | Steps1..100; request_id1..256 chars | Input/idempotency bounds | H | Active adapter validation; seed max2^53−1 at`:16` |
| `mcp_adapter/uploads.py:17` / `:18` / `:34` | Ticket TTL600s; max128 tickets;2 simultaneous transfers | Upload resource control | H policy | Active binary-upload route |
| `mcp_adapter/server.py:141` / `:142` | Seed ge0/leMAX_SEED; Steps ge1 | Pydantic tool input schema | S numeric contract; no maxLength/maxItems text limits found | Runner supplies stricter steps maximum; no general text-output-schema cap found |
| `mcp_adapter/server.py:155` | Documentation says dimensions16..16384/multiple8 | Tool description claim | **Documentation mismatch**, not enforcement | Actual PyTorch parser generally64..1536/multiple16 and pixel-tier bound; do not trust description as supported range |
| `mcp_adapter/__main__.py:23` |20s graceful shutdown | MCP Uvicorn stop lifecycle | H | Installed service also TimeoutStopSec40 at `/etc/systemd/system/radiance-mcp.service:11` |
| Staged router `internal/server/apimcp.go:43` |64KiB | Router documentation MCP request body | H resource guard | Separate `/api/mcp`-style router documentation endpoint, not image MCP listeners |
| Staged router `internal/mcptools/helpers.go:11` |16KiB MaxToolResultBytes | Router docs/source-tool text result truncation | H **actual tool-text truncation** | `CapResult` marks truncation and cuts near newline; distinct from chat response |
| Staged router `internal/mcptools/sourcecode/tools.go:21` | Grep max1000 matches; context max5; find default1000; ls default500; read max2000 lines; line max500 chars | Source-code tool search/read budget | H limits/defaults; some caller-adjustable within hard ceilings | Documentation MCP only; byte cap still applies |

The image adapter exposes plain string prompts/results and no general successful-text `maxLength` output schema was found in its source. This is bounded negative evidence about this adapter, not a claim that the MCP SDK or every remote client has no independent cap. The router docs MCP does have an explicit output-text cap as listed above.

## Client verification gap

The local paths `/root/.config/opencode` and `/root/.local/share/opencode` contain an old plugin/SDK install and logs/storage dated October2025. No current `opencode.json` or numeric current per-model output/reasoning settings were located in the inspected conventional config locations. No `auth.json`, stored messages/parts, or old log prompt content was read. SDK type declarations alone are not evidence of actual request values.

A current client could set `max_tokens`, `max_completion_tokens`, model `limit.output`, a reasoning budget, tool-result truncation, request timeout, or compaction policy independently of this service. Those are **pending/not verified** until numeric-only current client configuration or actual sanitized request metadata is available. This audit does not infer values from the current chat tool wrapper or recommend changing unseen client settings.

## Follow-through

The normal-chat2048 default was removed and the configurable 8,000/1,000 reasoning-token reminder cadence is live for Swift. The reminder preserves the model's ability to continue thinking; explicit finite client limits remain honored. The pipeline's other arbitrary limits should remain explicit in configuration where practical: media/transport budgets and deadlines protect resources, while model context/alignment/protocol invariants should be distinguished from optional policy. In particular, investigate the image-tool resolution-description mismatch and consider configuration for the600-token auxiliary expansion, router documentation16KiB text result, and image prompt20000-character limits if they affect a real workload. No recommendation here is an authorization to change/restart additional services.

Initial reviewer validation: source inspection, installed unit-file inspection, generated-vs-template comparison, and conventional client-file metadata/type inspection. No inference/performance tests were run by the pipeline reviewer. The later live-status update above was checked against the parent task's saved startup/capability/request receipts, rather than inferred from edited files. Pre-change table rows remain labeled historical evidence.

## 2026-11-10 request-waiting update

The audit above is a static snapshot. Workflow profiles now set
`queue.overflow_policy=wait` and `queue.wait_timeout=0`; the parsed queue remains
bounded while excess callers park before body parsing. Router concurrency gates
park rather than reject. Native `--admission-policy wait` preserves full KV
reservation while waiting for capacity. See [current API and policy](API_REFERENCES_AND_WAITING.md)
for model-specific multiple-reference support and unchanged resource constraints.
