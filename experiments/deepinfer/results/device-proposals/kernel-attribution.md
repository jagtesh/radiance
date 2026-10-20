# Native completion trace attribution

The two valid captures cover four selected decode steps each, not prefill or the entire request. Every recorded timestamp is complete, with zero dropped/pending records. They add diagnostic completion signals and timestamp harvesting; neither capture reports added barriers or per-kernel waits. These measurements are diagnostic, and trace-off runs remain the throughput evidence.

| Family | Baseline count | Baseline summed / union ms | Device count | Device summed / union ms |
|---|---:|---:|---:|---:|
| MXFP4 decode GEMM | 1316 | 109.383 / 99.564 | 1316 | 109.485 / 99.689 |
| BF16 m64 GEMM | 236 | 17.335 / 17.335 | 236 | 17.287 / 17.287 |
| LM WMMA | 4 | 8.415 / 8.415 | 4 | 8.426 / 8.426 |
| GDN recurrent update | 192 | 6.555 / 6.555 | 192 | 6.563 / 6.563 |
| Attention decode | 84 | 2.578 / 2.578 | 84 | 2.567 / 2.567 |
| W2A8 GEMM | 4 | 2.356 / 2.356 | 4 | 2.356 / 2.356 |
| RMSNorm + FP8 quant | 512 | 1.326 / 1.326 | 512 | 1.309 / 1.309 |
| Gated FP8 quant | 256 | 1.062 / 1.062 | 256 | 1.067 / 1.067 |

Each family union is computed separately. Families overlap, so these unions cannot be added or treated as mutually exclusive wall-time shares. The baseline overall observed union is 127.101 ms within a 143.143 ms span; device is 127.104 ms within 140.897 ms. Unobserved intervals total 16.042 and 13.792 ms respectively. They can contain barriers, scheduling, copies or uncaptured work and do not demonstrate physical GPU idle. Device median unobserved gap is 3.52 us; the largest is 437.585 us. Do not convert the span difference into a throughput claim from this single instrumented pair.

Ranked investigations supported by this capture:

1. **Optimize actual MXFP4 decode GEMMs first.** They dominate both summed duration and independent interval union. The `<128,1,true,true>` variant alone accounts for 66.316 ms device summed duration over 532 dispatches. Identify the actual weight/operator corresponding to each call before specializing tiles. Measure real-weight full chains and trace-off serving. The trace has no memory transaction counters, so it does not establish weight bandwidth as the bottleneck; combine timings with actual bytes and controlled tile/NT experiments.
2. **Measure BF16 projections and LM head separately.** BF16 GEMMs contribute 17.287 ms and LM WMMA 8.426 ms. The LM head has only four calls, so launch-count reduction alone is unlikely to address its kernel cost. Test actual shape/weight layouts, accumulation and top-k/argmax contracts rather than extrapolating from an activation microbenchmark.
3. **Investigate GDN recurrent update after matrix kernels.** Its 192 dispatches contribute 6.563 ms. Study state traffic and producer/consumer fusion with exact recurrence parity; it is more substantial here than all gated quant kernels together.
4. **Keep gated fusion scope proportional to evidence.** Existing gated quant costs 1.067 ms over all four device steps, including 256 calls. Removing these kernels alone has limited direct kernel-time headroom. A fusion must also improve GEMM scheduling or traffic to produce a larger gain; its serving benefit remains an experiment, not a consequence of fewer launches.
5. **Separate submission gaps from execution costs.** The trace supports investigating unobserved intervals and long-tail boundaries, but requires queue dependency/barrier and host correlation before attributing them to CPU launch starvation. Retain native completion capture as a diagnostic and compare uninstrumented runs.

Sampler phase union is only 0.090 ms in this greedy capture. This does not measure a stochastic top-k/pick chain, and cannot establish its performance for sampling/grammar workloads. Query phase union is 11.761 ms and target 114.242 ms; phase unions also require overlap caution.

Machine-readable family/variant/phase metrics, source paths, validation metadata and limitations are in `kernel-attribution.json`. Neither capture contains the new fused MXFP4 kernel, so these numbers characterize the baseline execution substrate rather than prove that fusion won.
