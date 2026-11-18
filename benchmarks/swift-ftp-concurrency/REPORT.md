# Radiance Swift FTP concurrency benchmark

2026-11-17 UTC · AMD Radeon AI PRO R9700 · Live Radiance manager

## Executive summary

**36 generation requests ran on the GPU at once.** All 100 clients finished the generation-only burst at 856 output tokens/sec aggregate and 15.2 tokens/sec per client on average. P95 time to first token was 2.21 seconds at 36 clients and 84.35 seconds at 100. The instrumented 100-client replay averaged 98.94% GPU busy. [1, 3]

**At 100 Pi agents Swift delivered about 208 output tokens/sec across active decode windows and 84 tokens/sec per decoding stream.** The card averaged 97.0% busy over the batch and Swift peaked at 19 GPU-running requests. The task batch averaged 130 output tokens/sec including startup, queueing, prompt processing and tools. All 100 agents used tools and 82 wrote the correct answer. [2, 3, 4]

## Generation throughput and queueing

![Aggregate throughput by simultaneous generation clients](throughput.png)

| Clients | Completed | Peak running | Output tokens | Aggregate tok/s | Mean client tok/s | Mean decode tok/s | P95 first token (s) | Batch time (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1/1 | 1 | 1000 | 109.35 | 109.35 | 109.77 | 0.04 | 9.15 |
| 4 | 4/4 | 4 | 4000 | 277.92 | 70.86 | 71.37 | 0.14 | 14.39 |
| 8 | 8/8 | 8 | 8000 | 470.39 | 60.6 | 61.17 | 0.23 | 17.01 |
| 12 | 12/12 | 12 | 12000 | 595.62 | 52.37 | 53.15 | 0.32 | 20.15 |
| 16 | 16/16 | 16 | 16000 | 706.51 | 47.02 | 47.89 | 1.3 | 22.65 |
| 24 | 24/24 | 24 | 24000 | 796.95 | 35.87 | 36.9 | 1.45 | 30.11 |
| 30 | 30/30 | 30 | 30000 | 833.73 | 29.41 | 30.37 | 2.93 | 35.98 |
| 36 | 36/36 | 36 | 36000 | 849.53 | 25.06 | 25.68 | 2.21 | 42.38 |
| 48 | 48/48 | 36 | 48000 | 785.88 | 22.11 | 30.8 | 40.86 | 61.08 |
| 64 | 64/64 | 36 | 64000 | 856.21 | 19.6 | 27.81 | 43.06 | 74.75 |
| 100 | 100/100 | 36 | 100000 | 856.46 | 15.24 | 26.3 | 84.35 | 116.76 |

At 36 and 100 clients, Swift delivered about 856 post-first tokens/sec across active decode windows. The synchronized bursts used 70–73 input tokens per request and delivered 343,000 output tokens, exactly 1,000 per request. Every request reported zero cached prompt tokens. Client throughput fell and time to first token rose as concurrency exceeded the worker's 36 slots. Throughput across the 30–100 client points varied with batch scheduling and the time the last requests finished. These single trials show a plateau around 800–860 output tokens/sec. [1]

## Pi tool calling and task completion

![Pi output throughput across active decode windows and over the full task batch](pi-throughput.png)

| Agents | Correct | Tool calls | Model turns | Output tokens | Batch output tok/s | Active decode window tok/s | Per-stream decode tok/s | Mean agent wall tok/s | Peak / mean running | Mean task (s) | Correct tasks/s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1/1 | 3 | 3 | 129 | 75.17 | 207.1 | 207.1 | 75.17 | 1 / 0.43 | 1.72 | 0.58 |
| 8 | 7/8 | 24 | 24 | 1017 | 120.85 | 191.9 | 116.3 | 15.93 | 8 / 5.29 | 7.99 | 0.83 |
| 16 | 15/16 | 49 | 49 | 2223 | 133.49 | 228.3 | 101.7 | 9.25 | 16 / 10.36 | 15.01 | 0.9 |
| 24 | 22/24 | 72 | 72 | 3231 | 134.68 | 218.5 | 91.9 | 6.04 | 18 / 12.88 | 22.36 | 0.92 |
| 36 | 30/36 | 109 | 109 | 4745 | 130.29 | 208.0 | 94.6 | 4.05 | 18 / 13.6 | 32.7 | 0.82 |
| 50 | 43/50 | 153 | 154 | 6773 | 130.93 | 207.8 | 85.2 | 3.01 | 19 / 14.12 | 45.13 | 0.83 |
| 75 | 64/75 | 230 | 228 | 10001 | 132.31 | 207.4 | 89.5 | 2.06 | 20 / 14.43 | 65.35 | 0.85 |
| 100 | 82/100 | 306 | 305 | 13049 | 130.1 | 208.3 | 84.3 | 1.53 | 19 / 14.67 | 86.2 | 0.82 |

Pi 1.3.0 ran each task in a separate directory with unique inputs and a checked answer. Tasks used five different operations and required agents to read two local files and write an answer with tools. Each model turn had a 192-output-token budget and natural stopping. Pi reported zero cached prompt reads. The highest measured rate across decode windows was 228 output tokens/sec at 16 agents. The highest full-batch rate was 135 output tokens/sec at 24 agents. At 100 agents, all 100 wrote an answer. The two-file cost-minus-credit task accounted for 11 of the 18 wrong answers. The other counts were inventory sum 17/20, sensor maximum 20/20, orders above threshold 18/20 and duration range 18/20. [2]

At 100 agents, Pi processed 211,819 input tokens and 13,049 output tokens, or 16.2 input tokens per output token. The 306 local tool calls took a combined 1.16 seconds of measured execution time, with possible overlap. At least one model turn was between its first and last token for about 61.2 of the 100.3 batch seconds. GPU busy averaged 99.2% for the 243 hardware samples inside those windows and 93.5% for the 156 samples outside them. Repeated prompt processing is a plausible contributor to the lower output rate. The samples measure device activity without attributing GPU kernel time to prefill or decode. [2, 3, 4]

## Hardware and scheduler

![GPU utilization, active sequences and latency by workload](capacity-facets.png)

| Workload | Clients | GPU busy mean / peak | Mean memory busy (%) | Peak VRAM (GiB) | Mean watts | Peak temp (°C) | Mean / peak running | Peak engine queue | Peak admission waiters |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| pi | 1 | 72.86% / 99.0% | 35.14 | 29.55 | 172.0 | 58.0 | 0.43 / 1 | 0 | 0 |
| pi | 8 | 92.59% / 100.0% | 41.85 | 29.55 | 277.41 | 62.0 | 5.29 / 8 | 7 | 0 |
| pi | 16 | 95.18% / 100.0% | 44.21 | 29.55 | 286.42 | 68.0 | 10.36 / 16 | 11 | 0 |
| pi | 24 | 95.54% / 100.0% | 44.45 | 29.55 | 288.22 | 71.0 | 12.88 / 18 | 21 | 0 |
| pi | 36 | 96.12% / 100.0% | 45.19 | 29.55 | 289.9 | 72.0 | 13.6 / 18 | 31 | 0 |
| pi | 50 | 96.66% / 100.0% | 45.47 | 29.55 | 291.53 | 73.0 | 14.12 / 19 | 44 | 0 |
| pi | 75 | 97.18% / 100.0% | 45.24 | 29.55 | 292.86 | 73.0 | 14.43 / 20 | 67 | 3 |
| pi | 100 | 96.99% / 100.0% | 45.63 | 29.55 | 292.84 | 74.0 | 14.67 / 19 | 65 | 28 |
| generation | 1 | 96.54% / 99.0% | 71.22 | 29.55 | 283.84 | 73.0 | 0.95 / 1 | 0 | 0 |
| generation | 12 | 98.42% / 100.0% | 69.74 | 29.55 | 299.49 | 73.0 | 11.22 / 12 | 11 | 0 |
| generation | 36 | 98.88% / 100.0% | 58.01 | 29.55 | 299.45 | 74.0 | 32.48 / 36 | 35 | 0 |
| generation | 100 | 98.94% / 100.0% | 58.24 | 29.55 | 298.97 | 74.0 | 33.03 / 36 | 57 | 28 |

Peak device-wide VRAM during the 100-agent run was 29.55 GiB of 31.86 GiB (92.7%). That includes weights and pools already allocated by Swift. GPU busy measures device activity, memory busy measures memory activity, and the worker's running counter measures scheduled sequences. These counters measure different aspects of saturation. Queue peaks in the two queue columns can occur at different times. [3]

![GPU activity and worker queues for 100 generation clients](generation-100-timeline.png)

![GPU activity and worker queues for 100 Pi agents](pi-100-timeline.png)

## Configuration and methods

- The production manager routed the Swift FTP preset to Swift Qwen3.8-27B MXFP4 with DFlash2. The temporary configuration used 36 slots, 1,152 tokens of model context, a 1,024-token batch budget, 72 engine admissions and 32 additional admission waiters. It kept FP32 recurrent state and a 15-token speculative window.
- A 100-slot launch with the original state precision and speculation failed its VRAM check. The fixed recurrent-state pool sought 29.77 GiB against a 12.65 GiB budget. Swift budgets this pool at startup for its configured slots. Shorter attention context reduces KV demand while leaving this recurrent allocation in place.
- The initial generation sweep captured request receipts and worker metrics. A serial replay at 1, 12, 36 and 100 clients captured full hardware telemetry. The replay at 100 clients delivered 862.9 output tokens/sec. Pi and generation workloads ran at different times. Each point used one trial.
- Batch output throughput is total output tokens divided by batch wall time. Mean client or agent wall throughput averages each process's own output tokens per elapsed second. First-token time includes queueing. Pi task times include process startup, tools and model turns. Completion-token usage includes reasoning output.
- Active decode window throughput divides tokens after each turn's first token by the union of first-to-last-token intervals. The union counts simultaneous decode intervals once and excludes gaps between turns. Per-stream decode throughput divides the same tokens by the sum of the individual decode durations. These wall-time measures can still include scheduling pauses and prefill of concurrent requests.
- Each Pi assistant turn was matched by response ID to a Radiance completion record. Prompt and output counts matched Pi usage on every turn. Radiance's logged decode rate divides post-first tokens by first-to-last-token seconds. The rate is rounded to one decimal, and journal receipt time approximates the last-token timestamp. Generation requests retained exact first-to-last-token durations and client completion timestamps.
- Hardware counters came from amdgpu sysfs on PCI device 0000:03:00.0, sampled about four times per second. Worker load was sampled about twice per second for generation and four times per second for Pi. Peaks are the largest samples captured.

Swift is back on the original production profile. The live worker reported 12 sequence slots and 24 engine admissions, the manager advertised the 262,144-token context, and an authenticated Swift FTP completion returned HTTP 200. During the earlier profile changes, Swift's KV save reached its eight-second budget and left some older cache entries unsaved.

## Sources

1. Generation results. [Request JSON](runs-1000.json) · [Summary CSV](summary.csv) · [Scheduler samples](live-load.jsonl)
2. Pi task verdicts, actual tool calls and timestamped tool events. [Task JSON](pi-sweep.json) · [Summary CSV](pi-summary.csv) · [Scheduler samples](pi-sweep-load.jsonl)
3. Hardware and replay evidence. [Hardware summary CSV](hardware-summary.csv) · [Hardware samples](hardware.jsonl) · [Replay requests](runs-instrumented.json) · [Replay scheduler samples](instrumented-load.jsonl)
4. Recovered server decode timings. [Decode summary CSV](decode-summary.csv) · [Joined Pi turn timings CSV](pi-decode-turns.csv)
