# Device-resident BLOCK proposal results

The implemented transport works, including stochastic sampling, and removes the separate query-to-host proposal wait. Its measured benefit is small: pooled generation throughput improves about 0.7–0.8%; total request throughput is nearly unchanged for long prompts. This is an experimental transport prototype, default off.

All 30 final logical cases passed: 23/23 paired requests have identical prompt hashes and complete token arrays (22/22 unprofiled, plus 1 diagnostic pair). There are no failed or missing cases in [measurements.json](measurements.json). All cases use C1/TP1, 114656 maximum context and 11264 MiB GPU headroom reserve, with the existing default GPU prefix snapshot cache. Binary SHA256 is `7382e796b52c3cd7ec0c16c5f44500984e9b3c80b67ee09ac42eeb2a5b5b1fbf`.

| Unprofiled workload | Generation TPS, baseline→device | Change | Request total TPS, baseline→device | Change |
|---|---:|---:|---:|---:|
| Greedy 8K, 512 output |129.48→130.45|+0.74%|79.44→79.62|+0.22%|
| Greedy 32K, 512 output |151.83→152.86|+0.68%|34.39→34.38|−0.04%|
| Stochastic 8K, temp 0.6, 512 output |110.32→111.16|+0.76%|71.56→71.87|+0.44%|
| Natural EOS, code+JSON |168.68→169.82|+0.68%|160.60→161.63|+0.64%|

Each row pools four requests per variant across two repeats. The 8K/32K and stochastic rows include code and prose. Generation TPS divides summed `predicted_n−1` by summed `predicted_ms`, following the server's first-token timing convention. Request total TPS divides summed output tokens by summed client elapsed seconds. These are exploratory small gains from a small sample; no confidence interval or statistically established production gain is claimed.

The code/JSON natural-EOS cases actually stopped at EOS: 342 and 46 tokens in each repeat/variant, below their 512 limits, with 4/4 paired requests exact. Output-budget cases 1, 2, 7, 8, 9 and 16 all emitted exactly their requested counts, stopped with `limit`, and matched 6/6 paired token arrays. These check commit/output boundaries; logs show verify depth 7 rather than a reduced trained query shape. Budget 1 needs no measured proposal verification; its transport logs come from the standard 16-token warmup.

The actual device route is evidenced by 1786 `block_device collect` lines, all `proposal_waits=0`, including warmups and diagnostics. Baseline logs contain zero such lines. Logged GPU/host acceptance comparisons reported no disagreement or identity failure. No drain occurred in this normally completing matrix; cancellation/recovery is recorded separately below. Counts audit route use, not per-request speedup, and there is no separate query-enqueue counter.

The final dataset uses [the grouped matrix](../../device-proposals-grouped-matrix.json): baseline phase 0, device phase 0, device phase 1, baseline phase 1, then two fresh diagnostic servers. Three resident unprofiled server groups plus two fresh trace groups executed all 30 cases. Each logical case retained its own warmup and prefix reset. Per-case `invocation.json` identifies its server group, model startup scope and log byte range; `groups/` retains complete startup/teardown logs. Earlier valid runs that reloaded for each case remain in [device-proposals-reload-valid](../device-proposals-reload-valid/) as separate evidence, not pooled here. [device-proposals-superseded-inert-dry](../device-proposals-superseded-inert-dry/) contains the initial no-op attempt: parser-default DRY breakers falsely prevented eligibility despite DRY multiplier 0. Those measurements cannot support transport claims.

The separate native traces cover steps 20..23 with 3376 baseline and 3388 device dispatches, including 3348 native tape-replay dispatches each. Both have complete selected dispatch coverage: zero dropped, pending, timestamp or initialization failures. Serving traces encounter no preexisting nonzero completion signal on these packets; preserving that case is covered separately by the native replay/event fixture. Trace signals and timestamp harvesting perturb execution, so the throughput table above uses trace-OFF cases.

Across the three observed query-end→next-target-start boundaries, baseline intervals are 0.499886, 0.370674 and 0.375165 ms; device intervals are 0.021600, 0.020520 and 0.020560 ms. Median interval shrinks 0.375165→0.020560 ms. The interval contains one observed metadata dispatch in baseline and two metadata/advance dispatches in device; it is not a measurement of physical GPU idle. The four target passes' observed interval unions are 114.166 versus 114.242 ms, and query unions 11.857 versus 11.761 ms. The improvement is consistent with removing a host round trip, rather than accelerating the model kernels. Raw traces and phase/boundary summaries are under [diagnostics](diagnostics/).

The prototype keeps proposal IDs on device through next-target submission, patches the committed target batch's IDs, and hydrates real host IDs at its existing completion fence before commit. It preserves positions, KV mappings and default cache behavior. It does **not** implement full-loop replay, target submission before the previous target's commit, device-resident scheduler admission/context decisions, or a monolithic target+context+query tape. Those wider replay opportunities remain untested. No claims about 8 hosted streams or increased context capacity follow from this C1 experiment.

## HTTP disconnect/recovery

Five actual socket disconnects were observed by the server; five immediately submitted recovery requests reproduced the baseline 128-token output exactly. See [validation](../device-proposals-cancellation/validation.json) and raw trials. No held-proposal drain was observed, and GPU query execution at disconnect was not proven. Native/scheduler fixtures separately cover pending ownership; do not describe this HTTP test as deterministic cancellation during a running GPU query.
