# Engine limits and built-in configuration audit

Audited 2026-11-10 against the checked-out production C++ engine, HTTP/API adapters,
scheduler, sampler, multimodal processors and shared ABI. This is the semantic companion
to the generated source inventory in `results/limits-audit-20261110/`; it groups related
constants and explains their effects. Source references are repository-relative, with
line numbers from this audit. Architecture-specific metadata and kernel shape support
can impose additional bounds; a numerical constant inventory alone cannot establish
what the running model supports.

**Live status:** the server was restarted with the matched runtime recorded in
[`results/unbounded-reasoning-20261110/`](../results/unbounded-reasoning-20261110/).
Its [`server-info.json`](../results/unbounded-reasoning-20261110/server-info.json)
reports output default `null`, output cap `null`, thinking budget `null`, reminders
enabled, initial threshold 8,000 and repeat interval 1,000. The uncapped request in
[`restart-warmup.json`](../results/unbounded-reasoning-20261110/restart-warmup.json)
answered `READY` and stopped naturally. The model verified live here is Swift;
profile migration alone does not establish that every catalog model has been loaded.

**Implemented reminder policy (changed 2026-11-13):** after **8,000 reasoning tokens**,
remind the model once to finish the essential reasoning, give its answer and call out
anything left for the next iteration. If it is still reasoning **1,000 tokens** after the
reminder began, the engine forces the reasoning-close marker and the reply starts. Both
thresholds are configurable. The reminder is not repeated. The 2026-11-10 policy repeated
it every 1,000 tokens and never forced a close; in production Swift copied the identical
reminders and restarted the same passage after each one, looping until the token limit, so
that policy is superseded. The response is not ended and no output ceiling is added. The
counter includes the injected reminder tokens. An interval shorter than the reminder is
raised to the reminder's token length. Strict non-lazy caller grammar and token
suppression retain priority; an incompatible reminder is skipped.

The uncapped response in
[`uncapped-over-2048.json`](../results/unbounded-reasoning-20261110/uncapped-over-2048.json)
generated **3,631 tokens** and stopped naturally. A separate deliberately short-cadence
test in [`recurring-reminder.json`](../results/unbounded-reasoning-20261110/recurring-reminder.json)
inserted **11 reminders**, allowed reasoning to continue and ended at the client's
explicit **1,024-token** limit under the superseded repeating policy. It showed finite
client caps remain effective; it does not establish that frequent reminders improve
answer quality. That test overrides the production cadence to 32/96 for a quick check.

**The important distinction for output:** base engine `auto` means the room left in the
configured model context, including both reasoning and final text. A fixed deployment
default of 2,048 is a policy choice, not a model requirement. Explicit client output or
thinking budgets remain effective. Removing that default does not make context, KV
memory, transport, scheduler admission, or client deadlines infinite.

**Parallel admission interaction:** `clamp_max_tokens` resolves an omitted/negative output
limit to remaining context. `Scheduler::runtime_reserved()` reserves the whole resulting
possible sequence, plus speculative lookahead, for every unfinished request. Therefore an
uncapped request can reserve approximately an entire context and concurrent uncapped
requests can receive capacity errors/429 even when their eventual answers would have
been short. This is a conservative reservation policy distinct from the physical KV
capacity. It is intentionally retained; changing it safely would require incremental
admission/growth and defined handling of capacity exhaustion, not a hidden output cap.

**2026-11-10 admission update:** the conservative KV reservation remains, but native
HTTP defaults to `--admission-policy wait`: slot exhaustion and transient shared-KV
contention/draining now park the request before any sequence starts. An impossible
batch still fails. Router and workflow queues also wait by default. The table below
is the original audit snapshot; see [current policy](API_REFERENCES_AND_WAITING.md)
for the changed defaults and remaining transport/websocket constraints.

Classification: **policy** = operator-selected/default behavior; **safety** = resource or
untrusted-input guard; **structural** = ABI, architecture, kernel or model geometry;
**client** = explicit request contract; **optimization** = bounded cache/heuristic that
can affect latency without imposing a total response-token count.

## Generation, reasoning and finishing

| Where | Setting / limit | Value and control | Classification / effect |
|---|---|---|---|
| `core/rad_core.h:1136` | Default generation allowance | `default_max_tokens=-1` means unset/auto; `--default-max-tokens auto` is 0 | Policy. Engine default uses remaining context; check deployment overrides separately. |
| `core/rad_core.h:1141` | Server output ceiling | `max_tokens_cap=0`, none; `--max-tokens-cap N` | Policy. Positive values clamp even an explicit larger request. |
| `core/server/oai.cpp:855` | Client output allowance | `max_tokens`, `max_completion_tokens`, `n_predict`; positive integer or negative for auto; explicit 0 refused | Client. Counts generated reasoning and answer together, not just visible answer. |
| `core/server/oai.cpp:1711` | Per-request ceilings | `max_prompt_tokens`, `max_tokens_cap`; positive limits apply before context clamp | Client/router alias policy. Can restrict a shared resident model without a second engine. |
| `core/server/oai.cpp:1729` | Context clamp | Output allowance becomes at most `max_ctx - prompt_tokens`; prompt must leave at least one output position | Structural/configured context. No sliding-context continuation is provided here. |
| `core/server/oai.cpp:1751` | Representation of output count | At most `INT32_MAX` when resolving remaining context; request field is `int32_t` | Structural integer representation, normally far above model context. |
| `core/server/oai.h:232` | Default reasoning budget | `default_thinking_budget=-1`, no budget; `--thinking-token-budget` is the existing explicit budget control | Policy. Keep disabled in the uncapped deployment; the periodic reminder must not set this field. |
| `core/server/oai.cpp:1775` | Request reasoning budget aliases | `thinking_token_budget`, `thinking_budget`, `thinking_budget_tokens`, `reasoning_budget_tokens`; negative means none | Client. Conflicting aliases refused; known single-token reasoning closer required for positive budget. |
| `core/sample/sampler.cpp:987` | Explicit budget enforcement | Existing positive thinking-budget path forces the reasoning-close token once counted reasoning body reaches that budget | Policy/client behavior. Applicable only when a positive budget is explicitly selected; keep separate from the requested reminder-only behavior. |
| `core/server/oai.h:234`, `core/server/oai.cpp:1843` | Initial reasoning reminder | Default threshold 8,000; `--thinking-wrapup-start`, request `thinking_wrapup_start` | Policy. Live Swift enabled; inserts a reminder, permits continued reasoning, sets no output allowance and forces no close marker. |
| `core/server/oai.h:235`, `core/server/oai.cpp:1877` | Repeated reasoning reminder | Every additional 1,000 reasoning-body tokens by default; `--thinking-wrapup-interval`, request `thinking_wrapup_interval` | Policy. Live Swift enabled. Count includes reminder tokens; effective interval at least reminder token length. Never a generation/reasoning cap. |
| `core/server/oai.cpp:1869`, `core/sample/sampler.cpp:991` | Reminder compatibility | Skip for non-lazy caller grammar, unknown reasoning span or suppressed reminder tokens; explicitly requested unknown span returns unsupported | Client correctness. Guidance must not defeat caller grammar/token suppression. |
| `core/rad_core.h:574` | Reasoning accounting | Reasoning tokens include markers; budget body counts tokens between markers | Accounting distinction. A displayed reasoning count can differ from the budget body count. |
| `core/rad_core.h:1161` | Reasoning presentation | `reasoning_format="auto"`; `none` leaves reasoning inline | Policy. Presentation only; it does not remove reasoning from output-token accounting. |
| `core/server/oai.h:212` | Effort and remapping | Deployment default effort, supported-template probe, optional `reasoning_effort_map` | Policy/model template. `xhigh` is not intrinsically a fixed engine thinking-token ceiling. |
| `core/sched/scheduler.cpp:2856` | Length finish | Stop at explicit/effective `max_tokens`, or configured context end; report `length` | Client/structural. The same termination covers reasoning and final text. |
| `core/sched/scheduler.cpp:2682` | EOS handling | `ignore_eos` defaults false; true suppresses EOS termination only | Client. Does not disable stop strings, output/context bounds, cancellation or errors. |
| `core/server/oai.cpp:918` | Stop-string count/bytes | Default at most 64 strings, each at most 4,096 bytes; `--max-stop-strings`, `--max-stop-bytes` | Safety/configurable. Matching stop can terminate a response before token allowance. |
| `core/text/tokenizer.h:263` | Stops versus thinking | Stops for a reply beginning in reasoning apply after its reasoning closer | Semantics. Reasoning text is protected from ordinary answer stops. |
| `core/server/server.cpp:727` | Stop-tail search work | `kStopTailBudget=16,384` units per drain | Safety/optimization. On exhaustion hold the unsent stop-prefix window; can delay chunks, not truncate total output. |
| `core/server/sink.h:63`, `core/server/sink.cpp:69` | Producer-to-HTTP backlog | 8,192 tokens by default, power-of-two ring; full ring fails request | Safety. This is unread backlog, not a total generation cap. Slow/unresponsive consumers can lose a long stream. |
| `core/server/sink.h:30` | Consumer polling | 25 ms default | Optimization. Wake notifications normally avoid waiting the entire interval. |
| `core/server/oai.cpp:345` | Generation wall-clock limit | Positive `t_max_predict_ms` refused as unimplemented | Feature boundary. No engine total-generation deadline is implemented by that field. |

## Context, memory, scheduling and admission

| Where | Setting / limit | Value and control | Classification / effect |
|---|---|---|---|
| `core/rad_core.h:869` | Model context | `max_ctx=0` uses training context; `--max-model-len N` overrides | Structural/configurable. Real context remains finite. RoPE overrides are a separate explicit policy. |
| `core/sched/scheduler.cpp:253` | Effective KV capacity | Binary-search `can_ever_fit` up to configured context; refuse a prompt too large for the pool | Structural memory bound. Pool can hold less than advertised trained context. |
| `core/sched/scheduler.cpp:321` | Runtime reservations | Sum aligned `prompt + max(max_tokens,1) + n_spec + 1` for waiting/running/preempted requests | Safety/policy. Full possible output reservation can reduce uncapped-request concurrency. |
| `core/sched/scheduler.cpp:354` | Runtime admission | Reject prompt+output above runtime context; reject reservation above remaining runtime token capacity or while draining | Safety/dynamic GPU policy. Distinct from scheduler slot count and HTTP queue size. |
| `core/sched/scheduler.cpp:465` | Outgoing capacity estimate | Bound requested output by remaining configured context | Safety. Prevents a large client allowance requesting impossible storage. |
| `core/rad_core.h:845` | Tokens in a scheduler step | 2,048; `--max-num-batched-tokens` | Policy/geometry. Chunk size, not total prompt or response length. Embedding inputs have an additional single-step condition. |
| `core/rad_core.h:863` | Physical sequence slots | 256 base default; `--max-num-seqs` | Policy/resource. Production profiles commonly set fewer. |
| `core/rad_core.h:1145` | Request fan-out | `--max-n`; 0 resolves to `max(8,max_seqs)` | Policy/safety. Parallel return choices consume separate requests/slots. |
| `core/rad_core.h:1148`, `core/server/server.cpp:61` | Total unfinished admission | `--max-queued-requests`; unset is `8 * normal_max_seqs` | Policy/safety. Count includes admitted unfinished work, not only queue waiters. |
| `core/rad_core.h:867` | Critic reserved slots | `critic_concurrency=0`, queue depth 8 | Policy. Critic concurrency adds physical slots beyond normal count. |
| `core/server/oai.cpp:899`, `core/sched/scheduler.cpp:347` | Critic bounds | Prompt at most 2,048 tokens; generation at most 128, cache disabled | Specialized policy/safety. Hidden fixed critic ceilings remain even with ordinary output default removed. |
| `core/sched/scheduler.cpp:365` | Embedding admission | Prompt must fit within `max_tok`, because an embedding input executes in one step | Structural/implementation boundary. A normal chat prompt can instead prefill in chunks. |
| `core/rad_core.h:851` | Busy prefill chunk | Auto `-1`; 0 uncapped within step; N caps mixed-work prefill chunk | Policy. Production can intentionally cap at 256 for decode fairness. |
| `core/rad_core.h:852`, `core/engine_bringup.cpp:1009` | Prefill interleave | Config share .25; bring-up default when omitted uses auto:1; explicit integer/auto share supported | Policy/optimization. Decode-only rounds between prefill chunks; impacts parallel TTFT/throughput. |
| `core/sched/scheduler.h:805` | Auto interleave estimator | EMA .25; maximum 64 decode-only steps | Optimization, fixed constants. Not an output limit. |
| `core/rad_core.h:862` | Preempted prefill escalation | 5,000 ms; `--preempt-wait-ms` | Policy/fairness. Then evict/preempt to obtain room rather than terminate generation. |
| `core/rad_core.h:886` | GPU unclaimed reserve | 96 MiB base default; `--gpu-headroom-mib`, or inverse `--gpu-memory-mib` | Safety/policy. Actual profile reserve can be much larger and reduces available KV/weight room. |
| `core/rad_core.h:910` | Host reserve | 4,096 MiB base default; `--host-headroom-mib` | Safety/policy. Startup planning accounts separately for pinned pools and tables. |
| `core/rad_core.h:909` | Host weight pool | 0 MiB base; `--host-pool-mib` | Policy/memory placement. Does not imply unlimited pageable/pinned host capacity. |
| `core/rad_core.h:915` | SSD weight spill | `weights_disk_tier=false` | Policy/performance safeguard. Must opt in; accidental spill can make each step much slower. |
| `core/rad_core.h:921` | Default table placement | Embedding RAM; ngram Auto, initially disk resolved; vision tower VRAM | Policy/memory placement. Placement fallback/explicit refusal can change where costs occur. |
| `core/rad_core.h:895` | KV/state representation | `bf16` KV, `f32` recurrent state; configurable KV `fp8`, `fp8_v4`, `k6_v4`, state `f16` if supported | Structural/configurable. Changes capacity and may change numerics; deployment FP8 is an override. |
| `core/rad_core.h:901` | Prefill FP8 | Off (0); qk/pv/both explicit | Policy/numerics. Independent from FP8 KV. |
| `core/rad_core.h:905`, `core/kvstream/plan.h:98` | Sparse KV streaming ring | Off (0); enabled resident ring raised to at least 32,768 tokens or one step's selection | Structural/optimization. Ring does not cap full logical context. |
| `core/kvstream/stage.h:78` | Streaming staging coalescing | Max 256 runs; merge gaps up to 16 blocks | Optimization/resource. Fixed staging implementation limits. |

## Prefix cache and checkpoints

| Where | Setting / limit | Value and control | Classification / effect |
|---|---|---|---|
| `core/rad_core.h:957` | Checkpoint interval | 2,048 tokens; `--checkpoint-interval` | Policy/optimization. Affects reusable recurrent-state checkpoints. |
| `core/rad_core.h:965` | Prefill span | 1 interval per span; `--prefill-span` | Policy/optimization. Wider spans omit internal checkpoints. |
| `core/rad_core.h:971` | Checkpoint slots | Auto -1; `--checkpoint-slots N` | Policy/resource. Pinned host snapshots are allocated at startup. |
| `core/mem/prefix.h:185` | Auto snapshot floor | 8 slots if wanted, but measured host room remains hard bound | Safety/optimization. Floor is not unconditional allocation under low RAM. |
| `core/mem/prefix.h:188` | Reduced host reserve floor | At least 1 GiB if reserve is reduced to fit minimum checkpoint store | Safety/policy. Can trade courtesy reserve for usable prefix caching. |
| `core/rad_core.h:972` | Prefix enabled/resume | Enabled; exact resume true; `--prefix-resume exact|nearest` | Policy/numerics. Exact may re-prefill a chunk to preserve cold-run geometry; nearest can differ at numerical ties. |
| `core/rad_core.h:982` | Snapshot retention | `geometric-backoff`; alternatives tip-only, keep-all | Policy/optimization. Bounded retention may discard old checkpoints. |
| `core/rad_core.h:997` | Idle host KV tier | 0 MiB, disabled; `--prefix-cache-mib` | Policy/resource. Enabled tier evicts LRU when full; no disk persistence. |
| `core/rad_core.h:1000` | Idle prefix lifetime | 3,600 s; `--prefix-cache-ttl 0` retains until pressure | Policy. Evicts cached idle context, not live requests. |
| `core/text/tokenizer.h:208` | Tokenizer segment cache | Cache segments >=64 bytes; default total 64 MiB | Optimization. LRU evictions cause retokenization, not token truncation. |

## Speculation, sampler and probability reporting

| Where | Setting / limit | Value and control | Classification / effect |
|---|---|---|---|
| `core/rad_core.h:1017` | Draft depth | Auto -1 uses trained draft depth; 0 off; `--num-speculative-tokens` | Policy/model geometry. DF16 explicitly selects 15 proposals plus one anchor. |
| `core/sched/draft.h:43` | Generic speculative arrays | 64 positions | Structural. Some flags/architectures accept strictly fewer. |
| `core/config.cpp:213` | CPU-first lookup capacity | Explicit capacity 3..63; 0 follows neural depth | Structural/configurable. Capacity is not an output limit. |
| `arch/qwen35_fp8/qwen35_fp8.cpp:320` | Qwen DFlash target history | `max_spec <=15`, i.e. at most 16 target verify rows | Structural safety. Wider GDN replay-factor layout not implemented; startup refuses unsafe history. |
| `arch/qwen35_fp8/qwen35_fp8.cpp:337` | DFlash query block | 2..`max_spec+1`, power of two | Structural. Convolution uses block-position bit mask. |
| `arch/qwen35_fp8/qwen35_fp8.cpp:368` | Operating/trained block mismatch | Allowed with note; trained block length comes from checkpoint | Model/performance. Larger block can reduce acceptance; not proof of faster decode. |
| `core/rad_core.h:1029` | Prompt lookup pattern | Minimum 2, maximum 4; `--spec-ngram-min/max` | Policy/optimization. These are match lengths, not proposed count. |
| `core/sched/ngram.h:39` | Lookup index geometry | Maximum ngram length 15; indexable token positions at most `2^27-1` | Structural. Checked independently of model context. |
| `core/rad_core.h:1032` | CPU-first cascade | Off by default; independent ngram capacity default0 | Policy. Neural-only DF16 profile explicitly disables this. |
| `core/rad_core.h:1031` | Draft window selection | Fixed default; adaptive optional | Policy/optimization. Adaptive ceiling remains startup depth. |
| `core/sched/draft.h:73` | Adaptive estimator constants | Hysteresis .02; hold8; half-life16; prior .8; minimum4 sequences; prior half-life32; min-depth1; min-chance.1; 5 cost classes | Optimization. Fixed learning heuristics can alter draft usage, not final token distribution. |
| `core/sched/lookup.h:77` | Lookup selector constants | Long match8; prior short0/long.8; prior-weight2; half-life8; row-cost.06; cost-half-life32; outlier4 after4 samples; 128 exact/32 band/160 total keys | Optimization. Can skip unprofitable proposals even when a match exists. |
| `core/rad_core.h:1037` | Short block switching | Auto -1; zero never; explicit sequence threshold supported | Policy/optimization. Auto uses no chain switch, tree threshold2. |
| `core/rad_core.h:1046` | Draft coupling | Off by default; `--draft-coupling on` | Policy/sampling. Different seeded outputs while preserving intended law; measured benefit is workload dependent. |
| `abi/rad_spechub.h:45` | Coupled serial-round state | 16 rounds | Structural. Recently widened to accommodate DF16; use matched plugins. |
| `abi/rad_spechub.h:292` | DFlash coupling geometry | K<=32 and R<=512 | Structural. Separate coupling ABI support from target GDN row limit. |
| `core/sample/host_ref.h:211` | Sampling candidate width | 1,024 candidates per rank; `top_k=0` means this width, not full vocabulary | Structural/semantic. Wide-vocabulary tails are absent after candidate selection. |
| `core/sample/host_ref.h:215`, `core/sample/sampler.cpp:155` | TP candidate merge | At most 4,096 merged; per-rank width reduced if needed | Structural/resource. Depends on tensor-parallel world size. |
| `core/sample/sampler.h:107`, `core/sample/sampler.cpp:903` | Penalty/DRY history | 2,048 token staging history, longer history truncated | Structural/behavioral. `repeat_last_n=-1` cannot override the device history capacity. |
| `core/rad_core.h:620` | Default repeat history | Last64 tokens; DRY defaults base1.75, allowed-length2, multiplier0; XTC probability0, threshold.1 | Policy. Request/server sampler defaults can override these. |
| `core/rad_core.h:612` | Base sampler defaults | Temperature1, top_k0, top_p1, min_p0, typical_p1, repeat penalty1, frequency/presence0 | Policy. Model metadata/generation config and deployment defaults take precedence where supported. |
| `core/server/oai.cpp:544` | API sampling ranges | Temperature[0,2], top_p/typical_p(0,1], min_p/XTC[0,1], presence/frequency[-2,2], repeat>0, DRY base>=1, allowed>=1, history>=-1 | Input validation policy. Values outside ranges return an error. |
| `core/sample/sampler.cpp:469` | Requested top_k support | Greater than available candidate width refused | Structural/validation. Parser accepting a positive integer is not proof the sampler supports it. |
| `core/rad_core.h:597` | Alternative logprobs | At most20 (`RAD_MAX_LOGPROBS`) | Structural/API cap. Internal summaries also retain sampled token. |
| `core/server/oai.cpp:323` | Unsupported sampler controls | Non-neutral logit_bias, mirostat, top_n_sigma, dynatemp_range, min_keep, best_of>1, post_sampling_probs refused | Feature boundary. These knobs do not silently implement the named algorithms. |

## JSON, tools, grammar and parsing

| Where | Setting / limit | Value and control | Classification / effect |
|---|---|---|---|
| `core/server/oai.cpp:117` | Request JSON values | `1,048,576 + 16*max_ctx` values | Safety. Stops parsed JSON expansion far below an unbounded tree. |
| `core/server/oai.h:675` | Request JSON nesting | 1,024 levels | Safety/stack. Exceeding parse depth is rejected. |
| `core/text/chat.cpp:141` | Tool schema nesting | 512 levels | Safety/stack. Separate from request JSON parse nesting. |
| `core/rad_core.h:1090` | Tool grammar strictness | `function` default; deployment flag controls mode | Policy. Strict syntax/schema can constrain text generation or produce request errors for unsupported schemas. |
| `core/sample/gbnf_internal.h:43` | Grammar compile expansion | 32 MiB beyond input text | Safety. Refuses amplifying constructions before excessive allocation. |
| `core/sample/gbnf_internal.h:47` | Grammar parenthesis nesting | 256 | Safety/stack. Compile rejection, not a generation allowance. |
| `core/sample/gbnf_internal.h:52` | Grammar active state | 16,384 stacks; 262,144 elements per set | Safety. Excessive ambiguity fails/refuses request. |
| `core/sample/gbnf_internal.h:59` | Grammar closure exploration | 1,048,576 work elements | Safety. Limits temporary exploration before the completed-state bound can be checked. |
| `core/sample/gbnf_internal.h:66` | Grammar operation work | Stack creation cost64; max `2^29` units per accept/mask | Safety/fairness. A runaway grammar may fail mid-generation rather than stall all requests. |
| `core/sample/gbnf_internal.h:74` | Grammar compilation work | `2^31` units | Safety/fairness. Compile is on admission thread, not scheduler. |
| `core/sample/gbnf_internal.h:79` | Cached grammar plan size | 64 MiB per plan | Safety/resource. Refuses oversized mask/trie plans. |
| `core/sample/gbnf_internal.h:83` | Idle grammar cache | 256 MiB pinned programs not held by a request | Optimization/resource. Active programs are retained; this is not a hard total active grammar-memory ceiling. |
| `core/sample/gbnf_internal.h:89` | Grammar memo bounds | `2^22` soft DFA elements; `2^23` hard walk elements | Safety/optimization. Soft exhaustion clears memo; hard operation exhaustion refuses/fails. |
| `core/server/json_partial.cpp:70` | Partial model JSON parser | Maximum depth256 | Safety. Protects stream handling from model-generated nesting; exceeding the limit makes partial completion fail. |
| `core/server/oai.cpp:456` | Diagnostic text snippet | Error/debug snippet shortened to128 bytes | Presentation/safety. Does not shorten prompts or model replies. |

## HTTP transport and streaming

| Where | Setting / limit | Value and control | Classification / effect |
|---|---|---|---|
| `core/rad_core.h:1164` | Initial HTTP workers | Auto one per core, at least4; `--http-threads` | Policy/resource. Worker count is separate from GPU concurrency. |
| `core/server/server.cpp:279` | Worker reserve and connection queue | Spare64; max workers=admission+criticqueue+64; accepted waiting connections64 | Safety/availability. Protects health/error endpoints during long generations. |
| `core/server/http.cpp:427` | Excess worker idle exit | 5 s | Optimization/resource. Pool shrinks after bursts. |
| `core/rad_core.h:1165` | Read timeout | 30 s; `--read-timeout` | Policy/safety. Silence while receiving a request, not total decode time. |
| `core/rad_core.h:1166` | Write timeout | 600 s; `--write-timeout` | Policy/safety. Maximum blocked socket write, not total response duration while chunks flow. |
| `core/rad_core.h:1167` | Keep-alive timeout | 5 s; `--keep-alive-timeout` | Policy/resource. Idle between requests, not an active SSE lifetime. |
| `core/rad_core.h:1168` | Request body | 512 MiB; `--max-body-mib` | Safety/configurable. Includes base64 media/JSON overhead. |
| `core/server/http.cpp:798` | Concurrent uploaded body memory | Default `8 * max_body_bytes`, i.e.4 GiB at512MiB/body; internal override field available | Safety. Over budget returns429. Distinct from one-body413. |
| `core/rad_core.h:1169` | Overload retry hint | 1 s; `--retry-after` | Policy/client behavior. Not a mandatory internal retry loop. |
| `core/server/http.cpp:874` | CORS preflight cache | 86,400 s | Protocol configuration. CORS is enabled by default and configurable separately. |

## Media, secondary endpoints and specialized models

| Where | Setting / limit | Value and control | Classification / effect |
|---|---|---|---|
| `core/mm/processor.h:148` | Source image/frame decoding | 67,108,864 pixels (`2^26`) before resize; `--max-source-pixels` for chat processor | Safety/configurable. Image-generation/shape/video-reference endpoints also have their own fixed defaults. |
| `core/mm/processor.h:110` | Video sampling defaults | 2fps; minimum4, maximum768 frames; at most768 output rows/frame | Policy/model preprocessing. Container values and media flags can override; these downsample/preprocess input. |
| `core/mm/processor.h:101` | Image/video token budgets | Model metadata sets pixel bands, patch limit, soft-token budgets, tiles, segment length and total video patches | Structural/configurable. Gemma trained soft budgets include70/140/280/560/1120. |
| `core/rad_core.h:1080` | Image-generation overrides | Max pixels/refs0 means model's; `--image-gen-max-pixels`, `--image-gen-max-refs` | Model/policy. Architecture and memory plan must support requested geometry. |
| `core/mm/media.h:86`, `core/mm/media.cpp:661` | Decoded audio truncation | Stop decoding at caller's `max_samples` | Structural/model preprocessing. Can truncate supplied clip; not a text output-token setting. |
| `core/server/speech.cpp:55` | Transcription output | 512 text tokens per clip, context-clamped | Specialized fixed policy. Long audio split into clips rather than one unlimited transcript generation. |
| `core/server/speech.cpp:57` | Transcription input duration | 3,600 s | Specialized safety policy. Decode at most this duration. |
| `core/server/speech.cpp:59` | Transcription batch wave | 8 clips | Scheduling optimization. Not total transcription length. |
| `core/server/realtime.cpp:67` | Realtime cadence | Step.5s; first pass.5s; settle after1s | Specialized policy. Streaming speech pass scheduling. |
| `core/server/realtime.cpp:74` | Realtime output per pass | 512 tokens | Specialized fixed policy. A session consists of many passes. |
| `core/server/realtime.cpp:76` | Realtime backlog | 16MiB queued; max120s or64 turns behind; min commit100ms | Safety/latency. Excess backlog is refused/closed rather than generating indefinitely behind realtime. |
| `core/server/realtime.cpp:85` | Realtime voice activity | Frames20ms,3 start frames, speech floor-55dB; input24kHz, model16kHz; prefix300ms/silence500ms defaults | Specialized policy. Request padding clamp0..2000ms; silence100..5000ms. |
| `core/server/speech_stream.cpp:54` | Speech websocket backlog | 16MiB message queue; pending text128KiB | Safety. Overflow/drop behavior can discard pending speech text, unrelated to chat max_tokens. |
| `core/server/speech_stream.cpp:126` | Concurrent speech sessions | Model `max_lanes` | Structural/admission. Excess sockets refused. |
| `core/server/audio_gen.cpp:134` | Audio generation frames | Default/max `info.max_frames`; client max_new_tokens is frames, duration alternative | Model structural. Not the ordinary chat token parameter. |
| `core/server/audio_gen.cpp:227` | Audio reference and prompt | `info.ref_max_samples`, `info.max_prompt` | Model structural. Excess prompt/reference refused or bounded at decoding. |
| `core/server/server.h:93` | Async generated media retention | TTL3,600s, max32 videos | Policy/resource. Completed jobs/media can expire; not decode-token limits. |
| `core/server/videos.cpp:166` | Video reference counts | At most9 images,3 videos,3 audios, additionally clamped by model support | Safety/model geometry. Fixed endpoint ceilings. |
| `core/server/videos.cpp:116` | Video reference source pixels | `2^26` | Safety. Pre-resize decode guard. |
| `core/server/videos.cpp:553` | Video output dimensions/duration | Model max area/aspect/side/steps/chunks, frames-per-chunk/tail and encoder geometry | Structural. Advertised max duration derived from frames/fps, not an independent generic token cap. |
| `core/server/images.cpp:302` | Generated image fan-out | n1..model max_lanes | Structural/admission. Geometry also bounded by latent max_tokens and conditioning max_cond_tokens/aux_max_tokens. |
| `core/server/shapes.cpp:116` | Shape generation controls | Steps2..model max_steps; model resolution band; input `2^26` pixels | Structural/safety. No relation to chat output allowance. |
| `core/server/oai.cpp:2884` | Rerank input | At most32,768 tokens, further clamped by context/embedding model max_input | Specialized fixed safety policy. Ordinary long-context chat is not capped here. |
| `core/server/server.cpp:2071` | Scoring input | At most32,768 or context-1, whichever lower | Specialized fixed policy. Separate from generation API. |
| `abi/rad_clef.h:23` | CLEF multiple-choice geometry | 64 questions,512 total options,8,192 total lexical tokens,32,768 prompt tokens | Structural. Dedicated ABI and buffers. |
| `abi/rad_laya.h:23`, `core/server/laya.cpp:236` | LAYA option scoring | At most255 options; head/model sequence budgets; minimum per-option reserve4 and head reserve16 | Structural/policy. Instruction/options can be truncated to fit declared scoring geometry. |
| `core/server/server.cpp:1687` | Infill extra context | Output reserve256 by default; keep only extra context that fits effective context minus fixed prompt minus reserve | Specialized policy. Older extra prefix tokens can be dropped intentionally. |

## ABI, LoRA and execution resource geometry

| Where | Setting / limit | Value and control | Classification / effect |
|---|---|---|---|
| `arch/common/rad_arch.h:42` | Architecture ranks | At most8 | Structural ABI/helper capacity. Not an HTTP parallel-request count. |
| `abi/rad_types.h:220` | Tensor dimensionality | Maximum rank6 | Structural ABI. Shape support can be narrower per kernel. |
| `abi/rad_encoding.h:101` | Weight encoding | At most8 planes; encoding strings24 bytes | Structural ABI/file representation. |
| `abi/rad_builder.h:369` | Row partition descriptors | At most8 parts | Structural ABI. |
| `core/rad_core.h:23` | Operation operands | At most32 | Structural execution representation. |
| `abi/rad_abi.h:405` | Fused-op descriptors | At most16 operands,12 params,8 temporary slots | Structural ABI. Unsupported fused geometry falls back/refuses according to available implementations. |
| `core/config.cpp:732`, `core/lora/config.h:31` | LoRA capacity/rank | Max-loras accepted0..64, rank1..512; default rank16 text/64 generator | Policy/structural. Number of loaded adapters can derive from configured list when no explicit count given. |
| `core/runtime/ctx.h:557` | Recorded execution cache | 24 LRU tapes; audit1,024 plays | Optimization. Extra shapes replay/re-record; does not truncate a request. |
| `core/runtime/tierexec.h:219` | Tiered execution ring | 4 | Structural/optimization. Transfer/compute staging depth. |
| `core/runtime/xprefetch.h:31` | Expert prefetch predictor | 2 slots,3 groups,16 rows,topK16,512 experts,4 pools,4 parts; grain2MiB | Structural/optimization. Wider passes skip prediction; actual inference can use other paths. |
| `core/rad_core.h:838` | Compressed TP wire floor | 128KiB; `--tp-wire-min-kb` | Policy/performance. Smaller collectives remain exact. |
| `core/rad_core.h:830` | Weight prefetch | Enabled | Policy/performance. Optional disable changes transfer overlap. |
| `core/rad_core.h:1211` | Expert pinning | Off0; explicit hottest fraction in(0,1] | Policy/memory placement. Pinned hot experts trade memory for fewer transfers. |
| `core/rad_core.h:1235` | Reference-kernel fallback | Refused unless `accept_reference_kernels` is explicitly enabled | Policy/performance guard. Unintended CPU/reference fallback would change speed radically. |

## Follow-up priorities

1. Deployment-only ordinary-chat generation/reasoning ceilings were removed and the
   configurable 8,000/1,000 reminder-only policy is live for Swift, as recorded above.
   Retain explicit caller contracts and real context/memory safety. Other catalog models
   inherit updated launch profiles; do not claim their GPU behavior from Swift's receipts.
2. Report the full-output reservation policy to callers using omitted output allowances;
   a future incremental-growth design should remain separate from this default change.
3. Expose accidental-loss risks clearly: consumer ring overflow, transport/client timeout,
   specialized speech truncation, and infill/scoring truncation are different finish modes.
4. Turn operationally useful fixed policies into documented settings where justified:
   critic budgets, transcript per-clip budgets, rerank/scoring length and stream backlog.
   Keep structural ABI/model guards until implementation and tests actually support more.
5. Do not interpret benchmark fixture lengths (512/2,000 generated tokens), temporary
   test-server contexts, or shape-selector thresholds as production output limits. They
   remain in the generated inventory with their paths so that their scope is inspectable.
