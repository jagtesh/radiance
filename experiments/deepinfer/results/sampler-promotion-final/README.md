# Sampler promotion validation

The production candidate promotes temperature/mask fusion and removes identity temperature launches. Prepared top-k remains research only: its first apparent improvement did not survive order-controlled repeats.

## Model observations

| Case | OK requests | Output tok/s | Median TTFT ms | Median token ms | JSON valid/checked |
|---|---:|---:|---:|---:|---:|
| [sampler-grammar-baseline-r0](sampler-grammar-baseline-r0/summary.json) | 2/2 | 39.227 | 156.502 | 24.454 | 2/2 |
| [sampler-grammar-baseline-r1](sampler-grammar-baseline-r1/summary.json) | 2/2 | 39.320 | 156.523 | 24.395 | 2/2 |
| [sampler-grammar-fused-r0](sampler-grammar-fused-r0/summary.json) | 2/2 | 39.253 | 156.810 | 24.433 | 2/2 |
| [sampler-grammar-fused-r1](sampler-grammar-fused-r1/summary.json) | 2/2 | 39.362 | 156.883 | 24.363 | 2/2 |
| [sampler-plain-baseline-r0](sampler-plain-baseline-r0/summary.json) | 4/4 | 141.162 | 138.578 | 6.337 | 0/0 |
| [sampler-plain-baseline-r1](sampler-plain-baseline-r1/summary.json) | 4/4 | 140.983 | 139.465 | 6.334 | 0/0 |
| [sampler-plain-fused-r0](sampler-plain-fused-r0/summary.json) | 4/4 | 141.403 | 138.985 | 6.326 | 0/0 |
| [sampler-plain-fused-r1](sampler-plain-fused-r1/summary.json) | 4/4 | 140.593 | 139.421 | 6.366 | 0/0 |
| [sampler-temp-last-baseline](sampler-temp-last-baseline/summary.json) | 2/2 | 83.160 | 154.443 | 10.892 | 0/0 |
| [sampler-temp-last-fused](sampler-temp-last-fused/summary.json) | 2/2 | 83.554 | 153.977 | 10.837 | 0/0 |

## Paired model comparisons

| Pair | Throughput change | TTFT change | Equal token arrays | Equal probability arrays |
|---|---:|---:|---:|---:|
| sampler-grammar-baseline-r0 → sampler-grammar-fused-r0 | 0.068% | 0.197% | 2/2 | 0/0 |
| sampler-grammar-baseline-r1 → sampler-grammar-fused-r1 | 0.108% | 0.230% | 2/2 | 0/0 |
| sampler-plain-baseline-r0 → sampler-plain-fused-r0 | 0.171% | 0.294% | 4/4 | 0/0 |
| sampler-plain-baseline-r1 → sampler-plain-fused-r1 | -0.276% | -0.031% | 4/4 | 0/0 |
| sampler-temp-last-baseline → sampler-temp-last-fused | 0.474% | -0.302% | 2/2 | 2/2 |

## Native medians over controlled order

| M | Masked | Temp | Split us | Temp/mask us | Prepared top-k us |
|---:|---|---:|---:|---:|---:|
| 1 | False | 0.600 | 305.312 | 293.448 | 318.885 |
| 1 | False | 1.000 | 240.973 | 215.784 | 241.305 |
| 1 | True | 0.600 | 208.913 | 197.167 | 284.319 |
| 1 | True | 1.000 | 225.410 | 208.563 | 298.421 |
| 2 | False | 0.600 | 185.178 | 184.015 | 189.171 |
| 2 | False | 1.000 | 194.895 | 194.986 | 213.249 |
| 2 | True | 0.600 | 209.636 | 190.489 | 275.125 |
| 2 | True | 1.000 | 206.459 | 207.905 | 290.525 |
| 4 | False | 0.600 | 181.895 | 184.122 | 186.826 |
| 4 | False | 1.000 | 194.704 | 194.511 | 212.192 |
| 4 | True | 0.600 | 211.359 | 195.737 | 278.252 |
| 4 | True | 1.000 | 212.448 | 211.065 | 295.327 |
| 8 | False | 0.600 | 183.820 | 185.031 | 193.906 |
| 8 | False | 1.000 | 201.925 | 201.808 | 219.223 |
| 8 | True | 0.600 | 201.457 | 197.579 | 298.865 |
| 8 | True | 1.000 | 209.649 | 212.386 | 312.532 |

## Issued stages

| Case | Temperature | Mask | Temp/mask | Ordinary top-k | Prepared top-k |
|---|---:|---:|---:|---:|---:|
| sampler-grammar-baseline-r0 | 191 | 191 | 0 | 191 | — |
| sampler-grammar-baseline-r1 | 191 | 191 | 0 | 191 | — |
| sampler-grammar-fused-r0 | 0 | 0 | 191 | 191 | 0 |
| sampler-grammar-fused-r1 | 0 | 0 | 191 | 191 | 0 |
| sampler-plain-baseline-r0 | 218 | 0 | 0 | 218 | — |
| sampler-plain-baseline-r1 | 218 | 0 | 0 | 218 | — |
| sampler-plain-fused-r0 | 218 | 0 | 0 | 218 | 0 |
| sampler-plain-fused-r1 | 218 | 0 | 0 | 218 | 0 |
| sampler-temp-last-baseline | 95 | 0 | 0 | 95 | — |
| sampler-temp-last-fused | 0 | 0 | 0 | 95 | 0 |

## Limits

- Prepared top-k initially appeared faster at M8, but order-controlled repeats overturned the signal; it remains experimental and off by default.
- Production fuses temperature/mask only when masking and nonidentity early temperature are both needed and no direct-greedy rows exist. Identity early-temperature dispatches are omitted.
- Native timings are synthetic complete sampling chains including reset copies, not model throughput. M counts sampled logits positions, not simultaneous hosted sessions. HIP-event intervals can include CPU launch gaps.
- The native temperature/mask M1 result at temperature0.6 is a component latency reduction; it must not be presented as a model throughput gain.
- Model runs are small paired exploratory samples. ABBA ordering reduces order bias but does not establish a population confidence interval or production p95.
- Sampler audit counters include warmup requests. The last saved record proves issued operations, not an exact count restricted to measured requests.
- Nonempty completion_probabilities arrays are compared exactly on matched prompts, including returned token logprobs, top alternatives, IDs and bytes. This establishes returned API numeric parity for those checked requests, not internal GPU state identity; requests without retained probability arrays are not numerically compared.
- Missing or failed cases remain visible. Exact token differences require investigation; unchanged sampling order and native candidate equality are separate evidence.

Full measurements and native correctness records: [measurements.json](measurements.json).
