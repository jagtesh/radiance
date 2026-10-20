# Shared C1 snapshot coexistence comparison

Completion: complete. Services restored: True.

Baseline and snapshot use one active sequence, 11 GiB GPU headroom, full configured context, repeated 8K code prompts and 128 output tokens while the existing ComfyUI workflow generates three images.

Equal-count warm comparison: 24 requests completed before both image cutoffs. Token IDs equal: True; prompt hashes equal: True.

| Metric | Baseline | Snapshot |
|---|---:|---:|
| Warm TTFT median | 808.67 ms | 109.71 ms |
| Generation rate median | 50.39 tok/s | 48.32 tok/s |
| Draft acceptance | 0.35 | 0.35 |

## Baseline

First LLM TTFT: 2559.90 ms. First image wall time: 43.70 s. Later image median: 40.92 s.
Later-image LLM delivery: 26.21 tok/s.
LLM delivered 3296 tokens inside the image exposure (26.25 tok/s). Successful snapshot restores: 0. Post-cutoff drain requests: 1.

| Image | First image | Wall seconds | Execution seconds | LLM tokens during image |
|---:|---|---:|---:|---:|
| 0 | True | 43.70 | 43.53 | 1151 |
| 1 | False | 40.90 | 40.71 | 1035 |
| 2 | False | 40.94 | 40.78 | 1110 |

## Snapshot

First LLM TTFT: 2599.39 ms. First image wall time: 43.79 s. Later image median: 38.30 s.
Later-image LLM delivery: 34.61 tok/s.
LLM delivered 3969 tokens inside the image exposure (32.97 tok/s). Successful snapshot restores: 31. Post-cutoff drain requests: 1.

| Image | First image | Wall seconds | Execution seconds | LLM tokens during image |
|---:|---|---:|---:|---:|
| 0 | True | 43.79 | 43.61 | 1318 |
| 1 | False | 38.30 | 38.13 | 1331 |
| 2 | False | 38.30 | 38.14 | 1320 |

## Interpretation limits

- Sequential baseline then candidate; no randomized shared ABBA and no p95 claim from three images.
- First LLM request and first image are reported separately; later images may reuse weights but prompts/seeds differ and encoder work is remote.
- Generation rate comes from server predicted_per_second; streamed delivery rate includes gaps and speculative bursts.
- All-request totals include the final in-flight LLM request after image completion; image-window delivery and before-cutoff comparisons exclude that drain.
- Matched request index/count does not match the diffusion phase each request overlapped.
- Snapshot restore count comes from successful restore log lines, not startup enablement; counters include final drain requests.
- This compares a C1/11 GiB configuration with unchanged deployment settings; workflow is remote text encoder and local VAE.

Raw request records, individual image records, server logs, workload hashes and restoration status remain beside this report. `shared-comparison.json` contains the matched indices, counts, all-request/drain splits and restore evidence.
