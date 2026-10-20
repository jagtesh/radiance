# C1 follow-up experiments

Single hosted sequence, TP1, 11 GiB reserve; M=8 native sampler means one speculative block, never eight hosted sessions.

Generated solely from saved artifacts by `followup_report.py`. Raw paths, SHA256 digests, invocations, request timings, matched prompt/token evidence and memory observations are in [measurements.json](measurements.json). This report excludes the earlier superseded profiles.

## Independent serving repeats

| Group | Variant | Runs | Total output tok/s, mean | Generation-only tok/s, mean | All TTFT ms, mean | Warm TTFT ms, mean | Warm generation ms, mean | Warm request s, mean |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| chat-natural-eos | baseline | 2 | 145.417 | 149.965 | 74.627 | — | — | — |
| chat-natural-eos | inline | 2 | 145.139 | 149.745 | 75.149 | — | — | — |
| prefix-eviction | baseline | 1 | 33.100 | 91.098 | 2475.249 | — | — | — |
| prefix-eviction | snapshot | 1 | 32.929 | 90.938 | 2493.081 | — | — | — |
| prefix-growing | baseline | 2 | 62.850 | 128.434 | 699.862 | 695.403 | 691.271 | 1.387 |
| prefix-growing | snapshot | 2 | 83.352 | 128.442 | 69.435 | 66.305 | 691.982 | 0.759 |
| prefix-moving-checkpoint | baseline | 1 | 50.048 | 98.918 | 932.424 | 844.959 | 1367.377 | 2.311 |
| prefix-moving-checkpoint | snapshot | 1 | 50.103 | 99.510 | 935.176 | 847.637 | 1361.124 | 2.304 |
| prefix-short16 | baseline | 1 | 12.453 | 63.661 | 689.279 | 688.618 | 236.038 | 0.923 |
| prefix-short16 | no-refill | 1 | 17.701 | 41.090 | 51.380 | 51.348 | 397.521 | 0.447 |
| prefix-snapshot | baseline | 2 | 46.639 | 74.269 | 680.150 | 679.150 | 1711.115 | 2.388 |
| prefix-snapshot | snapshot | 2 | 56.862 | 74.091 | 54.416 | 54.190 | 1715.392 | 1.768 |
| steady-32768 | baseline | 2 | 34.470 | 151.923 | 11488.575 | — | — | — |
| steady-32768 | inline | 2 | 34.502 | 152.142 | 11479.647 | — | — | — |
| steady-8192 | baseline | 2 | 79.552 | 129.478 | 2490.014 | — | — | — |
| steady-8192 | inline | 2 | 79.531 | 129.475 | 2491.790 | — | — | — |

Warm means `cache_n > 0`; cold requests are excluded from the warm columns. Generation-only throughput excludes prompt processing and the first generated token. Two ABBA observations per variant remain exploratory; individual requests are not independent repeat runs.

## Paired token evidence

- chat-baseline-r0 → chat-inline-r0: 3/3 exact token arrays; total throughput -0.556%, generation-only -0.498%.
- chat-baseline-r1 → chat-inline-r1: 3/3 exact token arrays; total throughput 0.174%, generation-only 0.206%.
- eviction-baseline → eviction-snapshot: 4/4 exact token arrays; total throughput -0.516%, generation-only -0.175%.
- growing-baseline-r0 → growing-snapshot-r0: 5/5 exact token arrays; total throughput 32.635%, generation-only 0.223%.
- growing-baseline-r1 → growing-snapshot-r1: 5/5 exact token arrays; total throughput 32.607%, generation-only -0.210%.
- moving-checkpoint-baseline → moving-checkpoint-snapshot: 4/4 exact token arrays; total throughput 0.110%, generation-only 0.598%.
- prefix-short16-baseline → prefix-short16-no-refill: 1/5 exact token arrays; total throughput 42.146%, generation-only -35.456%.
- prefix-baseline-r0 → prefix-snapshot-r0: 5/5 exact token arrays; total throughput 21.770%, generation-only -0.278%.
- prefix-baseline-r1 → prefix-snapshot-r1: 5/5 exact token arrays; total throughput 22.067%, generation-only -0.202%.
- steady-32768-baseline-r0 → steady-32768-inline-r0: 2/2 exact token arrays; total throughput 0.104%, generation-only 0.210%.
- steady-32768-baseline-r1 → steady-32768-inline-r1: 2/2 exact token arrays; total throughput 0.085%, generation-only 0.078%.
- steady-8192-baseline-r0 → steady-8192-inline-r0: 2/2 exact token arrays; total throughput -0.099%, generation-only -0.029%.
- steady-8192-baseline-r1 → steady-8192-inline-r1: 2/2 exact token arrays; total throughput 0.046%, generation-only 0.025%.

Matching requires request index, prompt SHA256, temperature and requested output length. Different outputs are evidence to inspect, not automatic proof of incorrect sampling.

## Snapshot execution and memory

- eviction-baseline: warm requests 0; after-reset captures 0, restores 0 / 0 potential warm opportunities; restored checkpoints []; peak sampled VRAM 20.636 GiB; configured reserve 11264 MiB.
- eviction-snapshot: warm requests 0; after-reset captures 16, restores 0 / 0 potential warm opportunities; restored checkpoints []; peak sampled VRAM 20.636 GiB; configured reserve 11264 MiB.
- growing-baseline-r0: warm requests 4; after-reset captures 0, restores 0 / 0 potential warm opportunities; restored checkpoints []; peak sampled VRAM 20.635 GiB; configured reserve 11264 MiB.
- growing-baseline-r1: warm requests 4; after-reset captures 0, restores 0 / 0 potential warm opportunities; restored checkpoints []; peak sampled VRAM 20.635 GiB; configured reserve 11264 MiB.
- growing-snapshot-r0: warm requests 4; after-reset captures 4, restores 4 / 4 potential warm opportunities; restored checkpoints [8192]; peak sampled VRAM 20.635 GiB; configured reserve 11264 MiB.
- growing-snapshot-r1: warm requests 4; after-reset captures 4, restores 4 / 4 potential warm opportunities; restored checkpoints [8192]; peak sampled VRAM 20.635 GiB; configured reserve 11264 MiB.
- moving-checkpoint-baseline: warm requests 3; after-reset captures 0, restores 0 / 0 potential warm opportunities; restored checkpoints []; peak sampled VRAM 20.636 GiB; configured reserve 11264 MiB.
- moving-checkpoint-snapshot: warm requests 3; after-reset captures 8, restores 3 / 3 potential warm opportunities; restored checkpoints [8192, 10240, 12288]; peak sampled VRAM 20.636 GiB; configured reserve 11264 MiB.
- prefix-baseline-r0: warm requests 4; after-reset captures 0, restores 0 / 0 potential warm opportunities; restored checkpoints []; peak sampled VRAM 20.635 GiB; configured reserve 11264 MiB.
- prefix-baseline-r1: warm requests 4; after-reset captures 0, restores 0 / 0 potential warm opportunities; restored checkpoints []; peak sampled VRAM 20.635 GiB; configured reserve 11264 MiB.
- prefix-short16-baseline: warm requests 4; after-reset captures 0, restores 0 / 0 potential warm opportunities; restored checkpoints []; peak sampled VRAM 20.635 GiB; configured reserve 11264 MiB.
- prefix-short16-no-refill: warm requests 4; after-reset captures 0, restores 0 / 0 potential warm opportunities; restored checkpoints []; peak sampled VRAM 20.642 GiB; configured reserve 11264 MiB.
- prefix-snapshot-r0: warm requests 4; after-reset captures 4, restores 4 / 4 potential warm opportunities; restored checkpoints [8192]; peak sampled VRAM 20.635 GiB; configured reserve 11264 MiB.
- prefix-snapshot-r1: warm requests 4; after-reset captures 4, restores 4 / 4 potential warm opportunities; restored checkpoints [8192]; peak sampled VRAM 20.635 GiB; configured reserve 11264 MiB.

Startup capacity lines, binary hashes, sampler acceptance, cache/recompute token counts and board power/temperature/clock source samples remain inspectable in measurements and raw artifacts. Growing-prefix cases append fixed user text per request, not generated assistant history. Warm target-cache hits can legitimately fall back if the single retained draft snapshot does not match the checkpoint/window; per-request restore positions and exact token comparisons are saved. The separate moving-checkpoint matrix appends a locally tokenized 2,245-token code suffix per request; actual distinct restored checkpoint positions, rather than the matrix name, establish whether checkpoint movement was exercised.

## Supplemental shape-cost and natural-EOS chat tests

| Case | Total tok/s | Generation-only tok/s | TTFT median ms | Draft acceptance |
|---|---:|---:|---:|---:|
| chat-baseline-r0 | 145.703 | 150.271 | 73.873 | 0.567 |
| chat-baseline-r1 | 145.131 | 149.660 | 75.380 | 0.567 |
| chat-inline-r0 | 144.894 | 149.522 | 76.360 | 0.567 |
| chat-inline-r1 | 145.385 | 149.969 | 73.937 | 0.567 |
| shape-true-no-drafter | 37.522 | 37.714 | 166.131 | — |
| shape-verify-0 | 32.095 | 32.209 | 143.774 | — |
| shape-verify-1 | 61.902 | 62.369 | 140.595 | 0.963 |
| shape-verify-2 | 88.893 | 89.917 | 143.218 | 0.932 |
| shape-verify-3 | 114.016 | 115.763 | 145.277 | 0.907 |
| shape-verify-4 | 134.481 | 136.940 | 145.124 | 0.861 |
| shape-verify-5 | 152.633 | 155.899 | 147.778 | 0.821 |
| shape-verify-6 | 163.497 | 167.178 | 145.435 | 0.754 |
| shape-verify-7 | 181.506 | 186.091 | 146.365 | 0.741 |

Shape cases are C1 only: fixed eight-row proposals with a verification-prefix sweep, plus a genuinely disabled drafter control. This is not an adaptive confidence controller. Natural-EOS chat uses actual rendered Qwen prompts; generated lengths can differ, so compare per-kind timings, finish status and paired tokens rather than interpreting aggregate throughput alone.

| Shape case | Mean charged decode iteration ms | Output tokens/iteration | Per-kind generation-only tok/s |
|---|---:|---:|---|
| shape-true-no-drafter | 26.510 | 0.999 | code: 37.742, prose: 37.686 |
| shape-verify-0 | 31.033 | 1.000 | code: 32.221, prose: 32.197 |
| shape-verify-1 | 31.434 | 1.962 | code: 61.252, prose: 63.528 |
| shape-verify-2 | 31.757 | 2.858 | code: 86.189, prose: 93.984 |
| shape-verify-3 | 32.051 | 3.713 | code: 108.065, prose: 124.642 |
| shape-verify-4 | 32.380 | 4.438 | code: 123.823, prose: 153.164 |
| shape-verify-5 | 32.615 | 5.090 | code: 136.309, prose: 182.066 |
| shape-verify-6 | 32.952 | 5.515 | code: 139.235, prose: 209.152 |
| shape-verify-7 | 33.181 | 6.181 | code: 151.808, prose: 240.378 |

Charged iteration time includes draft and driver work. It is not isolated target GEMM latency. Shape sweeps are single observations per depth; per-kind results are workload-dependent and do not establish an adaptive-controller gain.

## Native sampler components

| Logits rows M | Chain | Repeats | Mean µs/chain | Min–max µs/chain |
|---:|---|---:|---:|---:|
| 1 | reset_copy_only | 3 | 3.471 | 3.468–3.474 |
| 1 | split | 3 | 337.535 | 332.300–342.937 |
| 1 | temp_mask_fused | 3 | 320.089 | 316.934–324.075 |
| 8 | reset_copy_only | 3 | 12.577 | 12.464–12.666 |
| 8 | split | 3 | 335.518 | 334.795–335.892 |
| 8 | temp_mask_fused | 3 | 272.158 | 271.650–272.747 |

Synthetic complete native sampling chain with reset copy included; no serving/prefill/drafter cost. M denotes logits rows.

## Corrected serving profiles

- native-profile-grammar-fused: last of 3 cumulative tables; sampler 46.833 ms of 3403.618 ms (1.376%). Stage execution proof: `{"rank": 0, "sampled_steps": 85, "sampled_rows": 659, "successful_issues": {"penalties": 0, "dry": 0, "temperature": 0, "mask": 0, "temp_mask": 85, "argmax": 0, "topk": 85, "topp": 85, "minp": 0, "typical": 0, "xtc": 0, "late_temperature": 0, "pick": 85, "logprobs": 0, "other": 0}}`.
  - `sample_pick`: 85 calls, 0.653 ms; 7.682 µs/call.
  - `sample_temp_mask`: 85 calls, 2.915 ms; 34.294 µs/call.
  - `sample_topk`: 85 calls, 42.521 ms; 500.247 µs/call.
  - `sample_topp`: 85 calls, 0.744 ms; 8.753 µs/call.
- native-profile-grammar-split: last of 3 cumulative tables; sampler 47.732 ms of 3428.531 ms (1.392%). Stage execution proof: `{"rank": 0, "sampled_steps": 85, "sampled_rows": 659, "successful_issues": {"penalties": 0, "dry": 0, "temperature": 85, "mask": 85, "temp_mask": 0, "argmax": 0, "topk": 85, "topp": 85, "minp": 0, "typical": 0, "xtc": 0, "late_temperature": 0, "pick": 85, "logprobs": 0, "other": 0}}`.
  - `sample_mask`: 85 calls, 0.859 ms; 10.106 µs/call.
  - `sample_pick`: 85 calls, 0.670 ms; 7.882 µs/call.
  - `sample_temp`: 85 calls, 2.709 ms; 31.871 µs/call.
  - `sample_topk`: 85 calls, 42.748 ms; 502.918 µs/call.
  - `sample_topp`: 85 calls, 0.746 ms; 8.776 µs/call.
- native-profile-greedy: last of 2 cumulative tables; sampler 1.899 ms of 2348.683 ms (0.081%). Stage execution proof: `{"rank": 0, "sampled_steps": 54, "sampled_rows": 411, "successful_issues": {"penalties": 0, "dry": 0, "temperature": 0, "mask": 0, "temp_mask": 0, "argmax": 54, "topk": 0, "topp": 0, "minp": 0, "typical": 0, "xtc": 0, "late_temperature": 0, "pick": 0, "logprobs": 0, "other": 0}}`.
  - `sample_argmax`: 54 calls, 1.899 ms; 35.167 µs/call.
- native-profile-sampled: last of 2 cumulative tables; sampler 11.040 ms of 2124.327 ms (0.520%). Stage execution proof: `{"rank": 0, "sampled_steps": 47, "sampled_rows": 355, "successful_issues": {"penalties": 0, "dry": 0, "temperature": 47, "mask": 0, "temp_mask": 0, "argmax": 0, "topk": 47, "topp": 47, "minp": 0, "typical": 0, "xtc": 0, "late_temperature": 0, "pick": 47, "logprobs": 0, "other": 0}}`.
  - `sample_pick`: 47 calls, 0.392 ms; 8.340 µs/call.
  - `sample_temp`: 47 calls, 1.010 ms; 21.489 µs/call.
  - `sample_topk`: 47 calls, 9.173 ms; 195.170 µs/call.
  - `sample_topp`: 47 calls, 0.465 ms; 9.894 µs/call.

Only the last cumulative per-op table is counted; periodic and shutdown tables are never summed. Profiling alters scheduling and is not an end-to-end speed comparison.

## Planned gaps

The native timeline attempt is retained separately from successful serving cases:
- `/opt/radiance/experiments/deepinfer/results/followup-timeline/native-aql-code8k-timeline/timeline-analysis.json`: valid trace=False; sampler markers=0; startup failure=True. No idle-gap or pipeline-gain conclusion follows.

All cases in the saved follow-up/native-profile matrices have successful summaries.

Additional unmeasured work: full device-resident block look-ahead, an unfenced CPU/GPU idle-gap trace, multi-entry production draft-snapshot cache behavior, and fully helper-offloaded VAE shared inference.
