# Cumulative defaults on two repeated inputs

Complete matched-workload measurements.
Cases: 6/6; failures: 0; warm cache/provenance violations: 0; parity failures: 0. See [measurements.json](measurements.json).

C1/TP1, 11264 MiB reserve, 114656 context capacity. Two fixed approximately 8K code/prose inputs alternate serially, with six 128-token requests per case, temperature 0.6, seed 42, top-k 40 and top-p 0.9. These are repeated fixed inputs, not appended assistant conversation histories. Global order is original, current, wide, wide, current, original.

| Variant / subset | Requests | Total request TPS | Generation TPS | Median TTFT ms | Cached tokens |
|---|---:|---:|---:|---:|---:|
| original / all | 12/12 | 53.548 | 113.823 | 682.735 | 49152 |
| original / cold | 4/4 | 35.716 | 113.886 | 2468.304 | 0 |
| original / warm | 8/8 | 71.363 | 113.792 | 677.169 | 49152 |
| current / all | 12/12 | 65.029 | 114.460 | 51.398 | 65536 |
| current / cold | 4/4 | 35.613 | 114.481 | 2484.818 | 0 |
| current / warm | 8/8 | 110.779 | 114.449 | 45.332 | 65536 |
| wide / all | 12/12 | 65.297 | 115.306 | 51.241 | 65536 |
| wide / cold | 4/4 | 35.681 | 115.284 | 2482.612 | 0 |
| wide / warm | 8/8 | 111.621 | 115.317 | 44.727 | 65536 |

Cold means the first measured request of each kind in each case, regardless of any shared incidental cached prefix. Warm requires a later same-kind request with the identical prompt SHA and cache_n>0. Unverified warm candidates stay explicit in JSON and invalidate a completed gain claim. Generation TPS pools predicted_n−1 / predicted_ms; total request TPS pools output tokens / client elapsed seconds. TTFT is reported separately.

| Direct same-workload comparison / subset | Total TPS change | Generation TPS change | TTFT change | Exact prompt/token pairs |
|---|---:|---:|---:|---:|
| original→current / all | +21.44% | +0.56% | -92.47% | 12/12 |
| original→current / cold | -0.29% | +0.52% | +0.67% | 4/4 |
| original→current / warm | +55.23% | +0.58% | -93.31% | 8/8 |
| original→wide / all | +21.94% | +1.30% | -92.49% | 12/12 |
| original→wide / cold | -0.10% | +1.23% | +0.58% | 4/4 |
| original→wide / warm | +56.41% | +1.34% | -93.40% | 8/8 |
| current→wide / all | +0.41% | +0.74% | -0.30% | 12/12 |
| current→wide / cold | +0.19% | +0.70% | -0.09% | 4/4 |
| current→wide / warm | +0.76% | +0.76% | -1.33% | 8/8 |

Each comparison is measured directly on the same workload; percentages are never added across experiments or across cold/warm subsets. Wide means current defaults plus experimental MXFP4 folding; original is the frozen original binary, current is the promoted default configuration. Per-kind metrics, full token arrays, prompt hashes, binary hashes, raw counters and snapshot events remain in JSON.

| Variant | Capture events | Restore events | Summed capture payload bytes | Largest single capture bytes |
|---|---:|---:|---:|---:|
| original | 0 | 0 | 0 | 0 |
| current | 16 | 8 | 335544320 | 20971520 |
| wide | 16 | 8 | 335544320 | 20971520 |

Snapshot log counts are taken only after each case’s last prefix reset. Capture bytes are repeated copy payload, not simultaneous retained VRAM; restore bytes and live snapshot storage are unavailable from these logs. Default per-step proposal logs are Debug-only, so their absence here cannot establish route inactivity. Serialized two-input cache reuse demonstrates this workload only: no eight-stream capacity, full replay loop, head/state optimization or unmeasured remaining opportunity is claimed. Two repeats are exploratory; latency/generation gains are not statistical confidence estimates.
