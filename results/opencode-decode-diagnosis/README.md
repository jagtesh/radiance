# Live decode diagnosis, 2026-11-09 ~22:01 UTC

User reports OpenCode throughput in the seventies across Qwen3.8-27B variants.
Read-only inspection; no restart, model switch, cache discard or defaults change.
The preserved counters are aggregate server traffic, not proven to be exclusively
OpenCode. No private prompt bodies were collected.

Router journal shows Qwen AMD loaded at 21:35, with HTTP400 chat responses at
21:35 and 21:39, then Swift replacing Qwen AMD at 21:51. Current backend is the
matched ABI37 Swift DF16 release: 15 proposals, CPU-first off, FP8 KV, max normal
concurrency12. Qwen AMD's saved profile still selects the older runtime-budget
release and linear eight-row mode. Swift DF16 tuning did not update Qwen AMD.

At initial inspection Swift had completed 12 requests:

| Metric | Observed |
| --- | ---: |
| Mean full prompt length | 843242 / 12 = 70270 tokens |
| Generated tokens | 14508 |
| Sum of request decode time | 234.896 seconds |
| Aggregate output / summed decode time | 61.76 tok/s |
| Mean TTFT | 50.337 / 12 = 4.195 seconds |
| Draft proposals / accepted | 69945 / 9833 |
| Draft acceptance | 14.06% |
| Accepted proposals per verification round | 9833 / 4663 = 2.11 |
| Latest single-sequence step window | 52.815 ms per speculative step |
| Prefix hit rate | 89.96% |
| Preemptions / mixed prefill-decode steps | 0 / 0 |
| KV streaming / SSD traffic | off / zero |
| Tool-call finishes | 9 of 12 |

This confirms real slow decoding in the current traffic, beyond first-token
delay. These prompts are about 14 times the 5k benchmark screen. Low acceptance
means paying for 15 proposals and verification while advancing only about three
tokens per round. Longer-context attention is a plausible additional cost;
isolating its causal share requires matched requests, not these aggregate counts.
The cache is working, but prompt reuse does not eliminate decode attention over
the existing context. Counters provide no evidence of CPU/SSD weight streaming or
mixed prefill interference in this session. They do not establish actual client
sampling parameters, exact OpenCode throughput accounting, individual Qwen timings,
or that tool constraints caused rejection.

Next comparison should use one actual OpenCode request's context length, sampling
and tool schemas, preserving active cache, then compare trained DF8 with DF16 at
that same workload. Do not infer DF16 wins from short-context copy fixtures or
change temperature/grammar semantics merely to raise throughput. Current API
does not expose a per-request neural draft depth selector; changing startup depth
requires a separately authorized backend reload or implementing such a selector.

Receipts: `swift-metrics.prom`, `swift-server-info.json`, `router-journal.txt`.

## Follow-up investigation: individual requests and controlled resident tests

The user asked to dig into the slow recent runs after deploying DF16 profiles
for all downloaded DFlash models. The original aggregate snapshot above is
retained; subsequent diagnostic requests must not be attributed to OpenCode.

### Historical requests

`analyze-history.py` queries the router SQLite database read-only, bounded through
request2997. The export contains numeric timings and token counts only. Router
source `internal/server/metrics.go:buildMetrics` records native
`timings.predicted_per_second`, so these rates exclude prefill; its `input_tokens`
field is `prompt_n` (uncached input). Add `cache_tokens` to obtain full context.

| Model / request | Full prompt | Output | Decode tok/s | Draft acceptance | Approx. output/round | Approx. round ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen AMD 2975 | 29,006 | 259 | 78.91 | 33.0% | 3.31 | 41.92 |
| Qwen AMD 2985 | 39,056 | 1,346 | 99.11 | 34.1% | 3.39 | 34.18 |
| Swift 2986 | 40,414 | 593 | 72.58 | 13.6% | 3.04 | 41.83 |
| Swift 2991 | 77,121 | 6,327 | 50.22 | 10.3% | 2.55 | 50.69 |
| Swift 2995 | 86,721 | 3,044 | 65.14 | 16.1% | 3.42 | 52.43 |
| Swift 2996 | 89,806 | 1,714 | 173.33 | 54.1% | 9.11 | 52.57 |
| Swift 2997 | 91,556 | 164 | 71.73 | 18.6% | 3.79 | 52.85 |

Swift2995 and2996 have nearly the same round cost and context size, but the latter
advances 2.67 times farther per round. Thus context length alone cannot explain
all variation. Low proposal usefulness is a major measured contributor.

Across all 12 Swift requests, median decode was 71.73 tok/s and token-weighted
decode was 61.71 tok/s. Across 38 successful Qwen AMD requests, median was101.74
and weighted98.07 tok/s, with a range78.91–173.89. This includes short compatibility
requests and different tasks/contexts, and is not a controlled model comparison.

Twenty Qwen AMD HTTP request intervals overlap another by more than one second;
request2975 overlaps2974 and2976. This can contribute to Qwen latency, but includes
queue and prefill time and does not prove concurrent GPU decode. None of the Swift
HTTP intervals overlap by more than one second, consistent with its zero mixed
prefill/decode steps and preemptions. One-second database timestamps limit precision.

Earlier ~10K-context greedy DF16 coding confirmation produced5.95 tokens per
36.33ms round (~164tok/s). The real Swift traffic produced3.11 tokens per50.37ms
round (~62tok/s). This is an arithmetic decomposition of the observed gap, not an
isolated causal attribution: task, context, sampling, cache geometry and output
length all differ. The old copy tasks achieved12–14.5 tokens per round and are
especially favorable compared with the live workload.

### Controlled resident DF16 context/sampling screen

Executed `context-sampling-check.py` against the existing resident Swift DF16
process, without router/model restart, changing defaults or using another model.
Same coding task and repeated design notes; one512-token output per cell, seed42,
top_k20/top_p0.95. The repetition count changes the context length. No OpenCode
system prompt, actual tools or private content is used. These are diagnostic
screens, not sustained or natural-stop qualification.

| Prompt tokens | Temperature | Decode tok/s | Round ms | Accepted proposals/round |
| --- | ---: | ---: | ---: | ---: |
| 5,030 | 0 | 123.87 | 34.07 | 3.26 |
| 5,030 | 1 | 112.96 | 34.24 | 2.87 |
| 70,040 | 0 | 80.15 | 47.92 | 2.87 |
| 70,040 | 1 | 74.93 | 48.35 | 2.65 |

Long-context rounds cost about41% more in the greedy comparison, and acceptance
also falls. Greedy throughput drops35.3%; sampled throughput drops33.7%. Sampling
at the larger context reduces throughput another6.5% on this task. This reproduces
rates in the seventies with no OpenCode or tool grammar involved, and shows that
temperature alone is not the whole explanation. Changed context affects logits
as well as attention work; no kernel-level attribution has been measured.

All timing rows exclude prefill. Deliberately used `cache_prompt:false`: code
inspection confirmed it skips checkpoint reservation and prefix publication
(`core/sched/scheduler.cpp:reserve_ckpt`, `publish_prefix`). This prevents synthetic
test prefixes from displacing the user's active checkpoints. Prefill is repeated
and excluded, rather than claiming prefix reuse for these diagnostic requests.
All four requests preserved exactly95,776 cached production tokens, wrote zero
checkpoints, evicted zero prefixes and had zero mixed prefill/decode steps. The
initial/final stats and full timing receipts are under `context-sampling/`.

### Implementation finding and next candidates

`core/sample/accept.h` and `accept.cpp` show that the default uncoupled path accepts
only when the draft token equals the target's token (the target's sampled draw
at positive temperature). This preserves the target distribution but can accept
less than probability-coupled/rejection sampling. `core/config.cpp` already exposes
`--draft-coupling on`; the DFlash2 path and coupled verify are wired in
`core/engine_draft.cpp` and `core/sample/sampler.cpp`. It samples proposals from
their shortlist and couples the target draw to them. The declared contract keeps
the output distribution but changes continuation for a fixed seed. The current
deployment leaves coupling off. Its GPU cost, tool compatibility and quality need
measurement before promotion; no speedup is established here.

Another candidate is reducing wasted speculative work adaptively while retaining
DF16 capacity. In the original live position counters, the first seven proposals
account for8,674 accepted tokens; the last eight add1,159. Naively truncating those
same rounds would reduce output/round from3.109 to2.860, so the longer pass yields
only8.69% more output. An actual DF8 or short-pass run changes the proposal and
state geometry; this is a motivation to measure, not a DF8 speed prediction.
The user's selected DF16 defaults remain unchanged.

Exact historical sampling and tool schemas cannot be recovered: the active router
sets `captureBuffer:0`, and `/api/captures/2995` returns404 capture-not-found.
No evidence establishes that all this traffic came from OpenCode. The answer to
the pending sampling question can narrow the next comparison, but cannot replace
an actual matched request measurement.
