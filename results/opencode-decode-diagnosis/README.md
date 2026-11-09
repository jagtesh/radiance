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
